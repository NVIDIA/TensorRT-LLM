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
Seeding uses a provenance-keyed hard-link pool under the local root, bounded by a
node-wide byte cap and a free-space reserve.
Each process also starts a background thread that publishes newly compiled entries
through atomic renames in random key order, with a bounded final pass at clean exit.

Stdlib-only: ``tensorrt_llm._bootstrap`` imports this module lazily before ``import torch``.
"""

from __future__ import annotations

import atexit
import contextlib
import errno
import fcntl
import hashlib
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
_SEED_LOCK_FILE = ".seed.lock"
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
_TARGET_WIDE_ERRNOS = frozenset({errno.EROFS, errno.EACCES})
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
_CHANGED = "changed"
_OVER_BUDGET = "over_budget"

_INVENTORY_OK = "ok"
_INVENTORY_VANISHED = "vanished"
_INVENTORY_ERROR = "error"
_INVENTORY_TIMEOUT = "timeout"

_DST_MISSING = "missing"
_DST_EMPTY_DIR = "empty_dir"
_DST_OCCUPIED = "occupied"
_DST_ERROR = "error"

_KeyMarker = tuple[tuple[str, int, int, int], ...]
_StartupMarker = tuple[_KeyMarker, _KeyMarker]
_Anchor = tuple[str, tuple[int, int]]

# Private RNG keeps global random state untouched and avoids identical order across ranks.
_SHUFFLE_RNG = random.SystemRandom()

# Held flock descriptors keep this worker's slot reserved until process exit.
_held_locks: list[int] = []
# Auto-populated cache env vars in this process, so launchers strip only managed paths.
_managed_paths: dict[str, str] = {}


class _SeedDeadlineError(Exception):
    """Raised when the cooperative seeding deadline expires while waiting for the pool lock."""


class _SeedLockError(Exception):
    """Raised when the local seed admission lock cannot be opened or acquired."""

    def __init__(self, exc: OSError) -> None:
        super().__init__(exc)
        self.exc = exc


class _PublisherHandle:
    __slots__ = (
        "thread",
        "stop",
        "local_root",
        "target_root",
        "manifest_root",
        "done",
        "skip_markers",
        "invalid_markers",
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
        manifest_root: str,
        done: set[str],
        skip_markers: dict[str, _StartupMarker | None],
        failures: dict[str, int],
    ) -> None:
        self.thread = thread
        self.stop = stop
        self.local_root = local_root
        self.target_root = target_root
        self.manifest_root = manifest_root
        self.done = done
        self.skip_markers = skip_markers
        self.invalid_markers: dict[str, _KeyMarker] = {}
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


def _is_valid_tensordesc_meta(backend: str, td_meta: object) -> bool:
    """Validate Triton 3.9 ``tensordesc_meta`` list elements for ``backend``."""
    if not isinstance(td_meta, list):
        return False
    for item in td_meta:
        if not isinstance(item, dict):
            return False
        block_size = item.get("block_size")
        if (
            not isinstance(block_size, list)
            or not (1 <= len(block_size) <= 5)
            or not all(_is_pos_int(v) for v in block_size)
        ):
            return False
        if backend == "cuda":
            swizzle = item.get("swizzle")
            elem_type = item.get("elem_type")
            is_im2col = item.get("is_im2col", False)
            if not (
                _is_nonneg_int(swizzle)
                and isinstance(swizzle, int)
                and swizzle <= 6
                and _is_pos_int(item.get("elem_size"))
                and _is_nonneg_int(elem_type)
                and isinstance(elem_type, int)
                and elem_type <= 15
                and isinstance(item.get("fp4_padded"), bool)
                and isinstance(is_im2col, bool)
            ):
                return False
            if is_im2col and len(block_size) != 2:
                return False
        else:
            if not _is_pos_int(item.get("elem_bits")):
                return False
            pairs = item.get("interval_padding_pairs", [])
            if not isinstance(pairs, list) or len(pairs) > 1:
                return False
            if pairs and (
                not isinstance(pairs[0], list)
                or len(pairs[0]) != 2
                or not all(_is_nonneg_int(v) for v in pairs[0])
            ):
                return False
    return True


def _is_valid_triton_metadata(
    parsed: object,
    group_files: set[str],
    expected_stem: str | None = None,
) -> bool:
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
    if backend == "cuda":
        if not isinstance(parsed.get("launch_pdl"), bool):
            return False
        if not isinstance(parsed.get("instrumentation_mode", ""), str):
            return False
    tmem_size = parsed.get("tmem_size")
    if tmem_size is not None and not _is_nonneg_int(tmem_size):
        return False
    if "tensordesc_meta" in parsed:
        if not _is_valid_tensordesc_meta(backend, parsed["tensordesc_meta"]):
            return False

    expected_ext = _BACKEND_BINARY_EXT[backend]
    elf_files = [fname for fname in group_files if fname.endswith(_ELF_SUFFIXES)]
    if expected_stem is not None:
        return elf_files == [f"{expected_stem}{expected_ext}"]
    return len(elf_files) == 1 and elf_files[0].endswith(expected_ext)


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


def _stat_id(st: os.stat_result) -> tuple[int, int, int, int, int]:
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _read_stable_bounded(
    path: str,
    limit: int,
    expected_st: os.stat_result,
    min_age_s: float,
    now: float,
) -> tuple[bytes | None, str | None]:
    """Read up to ``limit`` bytes from ``path``, checking fstat age and file identity.

    Returns ``(data, None)`` on success, ``(None, YOUNG)`` if younger than ``min_age_s``,
    ``(None, _CHANGED)`` if replaced during read, or ``(None, None)`` if over ``limit``.
    """
    chunks: list[bytes] = []
    total = 0
    try:
        with open(path, "rb") as f:
            fst = os.fstat(f.fileno())
            if not stat.S_ISREG(fst.st_mode):
                return None, _CHANGED
            if _stat_id(fst) != _stat_id(expected_st):
                return None, _CHANGED
            if min_age_s > 0 and now - max(fst.st_mtime, fst.st_ctime) < min_age_s:
                return None, YOUNG
            while True:
                step = min(_READ_CHUNK_BYTES, limit - total + 1)
                chunk = f.read(step)
                if not chunk:
                    break
                total += len(chunk)
                if total > limit:
                    return None, _CHANGED if fst.st_size <= limit else None
                chunks.append(chunk)
            fst_after = os.fstat(f.fileno())
        cur_st = os.lstat(path)
    except FileNotFoundError:
        return None, _CHANGED
    if _stat_id(fst_after) != _stat_id(fst) or _stat_id(cur_st) != _stat_id(fst):
        return None, _CHANGED
    return b"".join(chunks), None


def _entry_within_limits(
    files: Mapping[str, bytes], max_entry_bytes: int = SEED_MAX_ENTRY_BYTES
) -> bool:
    """Return True when serialized manifest and total entry bytes fit within limits."""
    manifest_total = sum(
        len(data)
        for name, data in files.items()
        if name.startswith(_GROUP_PREFIX) and name.endswith(".json")
    )
    if manifest_total > _MAX_MANIFEST_BYTES:
        return False
    if max_entry_bytes > 0 and sum(len(data) for data in files.values()) > max_entry_bytes:
        return False
    return True


def _validate_entry(
    files: Mapping[str, bytes],
    dst_dir: str,
    max_entry_bytes: int = SEED_MAX_ENTRY_BYTES,
) -> dict[str, bytes] | str:
    """Validate one Triton cache entry and rewrite group ``child_paths`` to ``dst_dir``.

    Each ``__grp__<stem>.json`` must reference ``<stem>.json``, ``<stem>.<binary_ext>``,
    and valid UTF-8 text artifacts. Drops unreferenced files and enforces final size caps.
    """
    groups = [n for n in files if n.startswith(_GROUP_PREFIX) and n.endswith(".json")]
    if groups:
        out: dict[str, bytes] = {}
        referenced: set[str] = set()
        group_specs: list[tuple[str, set[str]]] = []
        for name in groups:
            stem = name[len(_GROUP_PREFIX) : -len(".json")]
            if not stem:
                return INVALID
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
            group_specs.append((stem, bases))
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
        for stem, bases in group_specs:
            meta_files = [b for b in bases if b.endswith(".json")]
            if meta_files != [f"{stem}.json"]:
                return INVALID
            meta = parsed_meta[meta_files[0]]
            if not _is_valid_triton_metadata(meta, bases, expected_stem=stem):
                return INVALID
            target_obj = meta["target"]
            assert isinstance(target_obj, dict)
            ext = _BACKEND_BINARY_EXT[str(target_obj["backend"])]
            binary_files.add(f"{stem}{ext}")

        for base in referenced:
            if base.endswith(".json"):
                continue
            data = files[base]
            if base in binary_files:
                if not _elf_complete(data):
                    return INVALID
            else:
                try:
                    data.decode("utf-8")
                except UnicodeDecodeError:
                    return INVALID
        if not _entry_within_limits(out, max_entry_bytes):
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
    if not _entry_within_limits(out, max_entry_bytes):
        return INVALID
    return out


def _read_entry(
    src_dir: str,
    dst_dir: str,
    min_age_s: float = 0.0,
    now: float | None = None,
    max_entry_bytes: int = SEED_MAX_ENTRY_BYTES,
    budget_bytes: int | None = None,
    expected_dir_st: os.stat_result | None = None,
    expected_child_stats: Mapping[str, os.stat_result] | None = None,
) -> dict[str, bytes] | str:
    """Read and validate the entry in ``src_dir`` for installation at ``dst_dir``.

    Checks timestamps, manifest references, file identity, and final byte limits before
    loading binary payloads. Returns ``_CHANGED`` when a file or bound directory changes
    identity during reading.
    """
    dir_st = os.lstat(src_dir)
    if not stat.S_ISDIR(dir_st.st_mode):
        return INVALID
    if expected_dir_st is not None and (
        dir_st.st_dev,
        dir_st.st_ino,
        dir_st.st_mtime_ns,
        dir_st.st_ctime_ns,
    ) != (
        expected_dir_st.st_dev,
        expected_dir_st.st_ino,
        expected_dir_st.st_mtime_ns,
        expected_dir_st.st_ctime_ns,
    ):
        return _CHANGED
    now = time.time() if now is None else now
    reg_stats: dict[str, os.stat_result] = {}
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
        reg_stats[name] = st
    if expected_child_stats is not None:
        if set(reg_stats) != set(expected_child_stats) or any(
            _stat_id(reg_stats[n]) != _stat_id(expected_child_stats[n]) for n in reg_stats
        ):
            return _CHANGED
    if not reg_stats:
        return INCOMPLETE
    if min_age_s > 0 and now - newest < min_age_s:
        return YOUNG

    groups = [n for n in reg_stats if n.startswith(_GROUP_PREFIX) and n.endswith(".json")]
    files: dict[str, bytes] = {}
    rewritten_manifest_bytes = 0
    if groups:
        total_group_sizes = sum(reg_stats[g].st_size for g in groups)
        if total_group_sizes > _MAX_MANIFEST_BYTES or (
            max_entry_bytes > 0 and total_group_sizes > max_entry_bytes
        ):
            return INVALID
        referenced: set[str] = set()
        group_read = 0
        for gname in groups:
            if reg_stats[gname].st_size <= 0:
                return INVALID
            rem_g = _MAX_MANIFEST_BYTES - group_read
            if max_entry_bytes > 0:
                rem_g = min(rem_g, max_entry_bytes - group_read)
            if rem_g <= 0:
                return INVALID
            gdata, status = _read_stable_bounded(
                os.path.join(src_dir, gname), rem_g, reg_stats[gname], min_age_s, now
            )
            if status is not None:
                return status
            if not gdata:
                return INVALID
            group_read += len(gdata)
            grp = _loads_utf8_json(gdata)
            children = grp.get("child_paths") if isinstance(grp, dict) else None
            if not isinstance(children, dict) or not children:
                return INVALID
            rewritten: dict[str, str] = {}
            for child, path in children.items():
                if not isinstance(child, str) or not isinstance(path, str):
                    return INVALID
                base = os.path.basename(path)
                if base != child:
                    return INVALID
                if base not in reg_stats or base in groups:
                    return INCOMPLETE
                referenced.add(base)
                rewritten[child] = os.path.join(dst_dir, base)
            rewritten_manifest_bytes += len(json.dumps({"child_paths": rewritten}).encode())
            files[gname] = gdata
        if rewritten_manifest_bytes > _MAX_MANIFEST_BYTES:
            return INVALID
        to_read = sorted(referenced)
    else:
        if any(not n.endswith(_ELF_SUFFIXES) for n in reg_stats):
            return INCOMPLETE
        to_read = sorted(reg_stats)

    if any(n.endswith(".json") and reg_stats[n].st_size > _MAX_MANIFEST_BYTES for n in to_read):
        return INVALID
    payload_est = sum(reg_stats[n].st_size for n in to_read)
    final_est = rewritten_manifest_bytes + payload_est
    if max_entry_bytes > 0 and final_est > max_entry_bytes:
        return INVALID
    if budget_bytes is not None and final_est > budget_bytes:
        return _OVER_BUDGET

    # Bound source reads independently of remaining node budget so oversized JSON is INVALID.
    hard_cap = max_entry_bytes if max_entry_bytes > 0 else 0
    total_payload = 0
    for name in to_read:
        if name.endswith(".json") and reg_stats[name].st_size > _MAX_MANIFEST_BYTES:
            return INVALID
        limit = _MAX_MANIFEST_BYTES if name.endswith(".json") else hard_cap
        if hard_cap > 0:
            rem = hard_cap - rewritten_manifest_bytes - total_payload
            if rem <= 0:
                return INVALID
            limit = min(limit, rem) if limit > 0 else rem
        if limit <= 0:
            limit = max(reg_stats[name].st_size, 1)
        data, status = _read_stable_bounded(
            os.path.join(src_dir, name), limit, reg_stats[name], min_age_s, now
        )
        if status is not None:
            return INCOMPLETE if (status == _CHANGED and not groups) else status
        if data is None:
            return INVALID
        total_payload += len(data)
        if budget_bytes is not None and rewritten_manifest_bytes + total_payload > budget_bytes:
            return _OVER_BUDGET
        files[name] = data
    if expected_dir_st is not None:
        after_dir = os.lstat(src_dir)
        if (after_dir.st_dev, after_dir.st_ino, after_dir.st_mtime_ns, after_dir.st_ctime_ns) != (
            dir_st.st_dev,
            dir_st.st_ino,
            dir_st.st_mtime_ns,
            dir_st.st_ctime_ns,
        ):
            return _CHANGED
    return _validate_entry(files, dst_dir, max_entry_bytes=max_entry_bytes)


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


def _key_dir_sig(key_dir: str) -> _KeyMarker | None:
    """Return a stat-only identity tuple for all regular non-skipped files in ``key_dir``."""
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


def _key_completion_marker(key_dir: str) -> _StartupMarker | None:
    """Return stat-only ``(groups, elfs)`` completion marker tuples for ``key_dir``.

    Inventories both group manifests and ELF binary files (even in incomplete keys) so
    deleting sibling IR files never exposes an untouched binary for publication.
    """
    groups: list[tuple[str, int, int, int]] = []
    elfs: list[tuple[str, int, int, int]] = []
    try:
        for fname in os.listdir(key_dir):
            if fname.startswith(_SKIP_PREFIXES):
                continue
            st = os.lstat(os.path.join(key_dir, fname))
            if stat.S_ISLNK(st.st_mode):
                return None
            if not stat.S_ISREG(st.st_mode):
                continue
            item = (fname, st.st_ino, st.st_size, st.st_mtime_ns)
            if fname.startswith(_GROUP_PREFIX) and fname.endswith(".json"):
                groups.append(item)
            elif fname.endswith(_ELF_SUFFIXES):
                elfs.append(item)
    except OSError:
        return None
    groups.sort()
    elfs.sort()
    return tuple(groups), tuple(elfs)


def _startup_key_markers(
    local_root: str, deadline: float | None = None
) -> dict[str, _StartupMarker | None] | None:
    """Inventory existing keys and completion markers in ``local_root`` before publishing.

    Returns ``None`` if listing ``local_root`` fails (callers then disable publishing).
    Keys left unclassified when ``deadline`` expires map to ``None`` and stay suppressed.
    """
    try:
        names = sorted(os.listdir(local_root))
    except OSError:
        return None
    markers: dict[str, _StartupMarker | None] = {}
    expired = False
    for key in names:
        if key.startswith(_SKIP_PREFIXES):
            continue
        if not expired and deadline is not None and time.monotonic() > deadline:
            expired = True
        if expired:
            markers[key] = None
            continue
        key_dir = os.path.join(local_root, key)
        try:
            st = os.lstat(key_dir)
        except OSError:
            markers[key] = None
            continue
        if not stat.S_ISDIR(st.st_mode):
            continue
        markers[key] = _key_completion_marker(key_dir)
    return markers


def _walk_dir_inodes(
    root_dir: str,
    seen_inodes: dict[tuple[int, int], int],
    deadline: float | None,
    *,
    allow_missing_root: bool = False,
) -> str:
    """Collect unique regular-file inode sizes under ``root_dir``, including hidden staging.

    Returns ``_INVENTORY_OK``, ``_INVENTORY_VANISHED`` (when a listed child vanished),
    ``_INVENTORY_TIMEOUT`` (when ``deadline`` expired), or ``_INVENTORY_ERROR``.
    """
    try:
        entries = os.listdir(root_dir)
    except FileNotFoundError:
        return _INVENTORY_OK if allow_missing_root else _INVENTORY_VANISHED
    except OSError:
        return _INVENTORY_ERROR
    for name in entries:
        if deadline is not None and time.monotonic() > deadline:
            return _INVENTORY_TIMEOUT
        if name in (_LOCK_FILE, _SEED_LOCK_FILE, _MARKER_FILE):
            continue
        path = os.path.join(root_dir, name)
        try:
            st = os.lstat(path)
        except FileNotFoundError:
            return _INVENTORY_VANISHED
        except OSError:
            return _INVENTORY_ERROR
        if stat.S_ISREG(st.st_mode):
            seen_inodes.setdefault((st.st_dev, st.st_ino), st.st_size)
        elif stat.S_ISDIR(st.st_mode):
            sub_status = _walk_dir_inodes(path, seen_inodes, deadline, allow_missing_root=False)
            if sub_status != _INVENTORY_OK:
                return sub_status
    if deadline is not None and time.monotonic() > deadline:
        return _INVENTORY_TIMEOUT
    return _INVENTORY_OK


def _node_cache_bytes(
    pool_root: str | None,
    dst_root: str,
    budget_root: str | None,
    deadline: float | None = None,
) -> int | str:
    """Count unique regular-file bytes across ``pool_root`` and managed local Triton slots.

    Includes surviving hidden staging files. Returns an ``int`` on complete inventory, or
    ``_INVENTORY_VANISHED``, ``_INVENTORY_TIMEOUT``, or ``_INVENTORY_ERROR``.
    """
    seen_inodes: dict[tuple[int, int], int] = {}
    if pool_root is not None:
        status = _walk_dir_inodes(pool_root, seen_inodes, deadline, allow_missing_root=True)
        if status != _INVENTORY_OK:
            return status
    status = _walk_dir_inodes(dst_root, seen_inodes, deadline, allow_missing_root=False)
    if status != _INVENTORY_OK:
        return status
    if budget_root is not None:
        try:
            names = os.listdir(budget_root)
        except OSError:
            return _INVENTORY_ERROR
        for name in names:
            if deadline is not None and time.monotonic() > deadline:
                return _INVENTORY_TIMEOUT
            if not (name.startswith(_SLOT_PREFIX) and name[len(_SLOT_PREFIX) :].isdigit()):
                continue
            triton_dir = os.path.join(budget_root, name, "triton")
            if triton_dir == dst_root:
                continue
            status = _walk_dir_inodes(triton_dir, seen_inodes, deadline, allow_missing_root=True)
            if status != _INVENTORY_OK:
                return status
    if deadline is not None and time.monotonic() > deadline:
        return _INVENTORY_TIMEOUT
    return sum(seen_inodes.values())


@contextlib.contextmanager
def _pool_lock(lock_path: str, deadline: float | None = None) -> Iterator[None]:
    """Serialize node-wide seed admission on ``lock_path`` and unlock explicitly on exit."""
    open_flags = os.O_CREAT | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(lock_path, open_flags, 0o600)
    except OSError as exc:
        raise _SeedLockError(exc) from exc
    locked = False
    try:
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                locked = True
                break
            except OSError as exc:
                if exc.errno not in (errno.EAGAIN, errno.EWOULDBLOCK):
                    raise _SeedLockError(exc) from exc
                if deadline is not None and time.monotonic() > deadline:
                    raise _SeedDeadlineError("seed pool lock timed out") from exc
                time.sleep(0.005)
        try:
            yield
        finally:
            if locked:
                try:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                except OSError:
                    pass
    finally:
        os.close(fd)


def _remove_dir_with_deadline(path: str, deadline: float | None) -> bool:
    """Remove directory tree ``path``, checking ``deadline`` before each unlink and rmdir.

    Restores ``path``'s original mtime when interrupted so the next sweep resumes promptly.
    """
    orig_times: tuple[int, int] | None = None
    try:
        st = os.lstat(path)
        orig_times = (st.st_atime_ns, st.st_mtime_ns)
    except OSError:
        return True
    removed = False
    try:
        with os.scandir(path) as it:
            for entry in it:
                if deadline is not None and time.monotonic() > deadline:
                    return False
                try:
                    if entry.is_dir(follow_symlinks=False):
                        if not _remove_dir_with_deadline(entry.path, deadline):
                            return False
                    else:
                        os.unlink(entry.path)
                except OSError:
                    continue
        if deadline is not None and time.monotonic() > deadline:
            return False
        os.rmdir(path)
        removed = True
    except OSError:
        return True
    finally:
        if not removed and orig_times is not None:
            try:
                os.utime(path, ns=orig_times)
            except OSError:
                pass
    return True


def _sweep_pool_temps_if_uncontended(
    pool_root: str,
    lock_path: str,
    now: float,
    deadline: float | None = None,
) -> None:
    """Remove aged ``.trtllm.*`` dirs in ``pool_root`` if the pool lock is free and time remains."""
    if deadline is not None and time.monotonic() > deadline:
        return
    open_flags = os.O_CREAT | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(lock_path, open_flags, 0o600)
    except OSError:
        return
    locked = False
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            locked = True
        except OSError:
            return
        try:
            with os.scandir(pool_root) as it:
                for entry in it:
                    if deadline is not None and time.monotonic() > deadline:
                        return
                    if not entry.name.startswith(".trtllm."):
                        continue
                    try:
                        st = entry.stat(follow_symlinks=False)
                        if deadline is not None and time.monotonic() > deadline:
                            return
                        if stat.S_ISDIR(st.st_mode) and now - st.st_mtime >= STALE_TMP_AGE_S:
                            if not _remove_dir_with_deadline(entry.path, deadline):
                                return
                    except OSError:
                        continue
        except OSError:
            return
    finally:
        if locked:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
        os.close(fd)


def _pool_entry_name(
    key: str, src_real_root: str, src_dir: str, src_st: os.stat_result
) -> tuple[str, dict[str, os.stat_result]]:
    """Return an immutable provenance-scoped pool name and the child stat snapshot it hashes."""
    h = hashlib.sha256()
    h.update(os.fsencode(src_real_root))
    h.update(f":{src_st.st_dev}:{src_st.st_ino}:{src_st.st_mtime_ns}:{src_st.st_ctime_ns}".encode())
    child_stats: dict[str, os.stat_result] = {}
    for fname in sorted(os.listdir(src_dir)):
        if fname.startswith(_SKIP_PREFIXES):
            continue
        fst = os.lstat(os.path.join(src_dir, fname))
        if stat.S_ISREG(fst.st_mode):
            child_stats[fname] = fst
            h.update(b"\0")
            h.update(os.fsencode(fname))
            h.update(
                f":{fst.st_dev}:{fst.st_ino}:{fst.st_size}:{fst.st_mtime_ns}:{fst.st_ctime_ns}".encode()
            )
    return f"{key}.{h.hexdigest()[:12]}", child_stats


def _unlinked_old_pool_gens(pool_root: str, key: str, keep_name: str) -> list[tuple[str, int]]:
    """Return older ``<key>.*`` pool directories whose files have no remaining worker links."""
    prefix = f"{key}."
    reclaimable: list[tuple[str, int]] = []
    try:
        names = os.listdir(pool_root)
    except OSError:
        return reclaimable
    for name in names:
        if not name.startswith(prefix) or name == keep_name:
            continue
        pdir = os.path.join(pool_root, name)
        try:
            if not stat.S_ISDIR(os.lstat(pdir).st_mode):
                continue
            total = 0
            can_retire = True
            for fname in os.listdir(pdir):
                st = os.lstat(os.path.join(pdir, fname))
                if not stat.S_ISREG(st.st_mode) or st.st_nlink > 1:
                    can_retire = False
                    break
                total += st.st_size
            if can_retire and total > 0:
                reclaimable.append((pdir, total))
        except OSError:
            continue
    return reclaimable


def _retire_pool_dirs(pool_root: str, dirs: list[tuple[str, int]]) -> None:
    """Hide old pool directories atomically under ``.trtllm.retiring.*``, then remove them."""
    for pdir, _ in dirs:
        hidden = os.path.join(pool_root, f".trtllm.retiring.{os.getpid()}.{uuid.uuid4().hex}")
        try:
            os.rename(pdir, hidden)
        except OSError:
            continue
        shutil.rmtree(hidden, ignore_errors=True)


def _prepare_link_plan(
    src_dir: str,
    dst_dir: str,
    *,
    max_entry_bytes: int = SEED_MAX_ENTRY_BYTES,
) -> tuple[set[str], dict[str, bytes]] | None:
    """Validate an immutable local directory and build ``(link_names, rewritten_groups)``.

    Checks metadata, exact ``__grp__<stem>.json`` stem matching, ELF completeness, UTF-8
    text artifacts, and final destination size limits.
    """
    try:
        if not stat.S_ISDIR(os.lstat(src_dir).st_mode):
            return None
        reg_sizes: dict[str, int] = {}
        for fname in os.listdir(src_dir):
            if fname.startswith(_SKIP_PREFIXES):
                continue
            st = os.lstat(os.path.join(src_dir, fname))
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
            stem = gname[len(_GROUP_PREFIX) : -len(".json")]
            if not stem:
                return None
            try:
                gdata = _read_bounded(os.path.join(src_dir, gname), _MAX_MANIFEST_BYTES)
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
                rewritten[child] = os.path.join(dst_dir, base)
            meta_files = [b for b in bases if b.endswith(".json")]
            if meta_files != [f"{stem}.json"]:
                return None
            mfile = meta_files[0]
            if reg_sizes[mfile] > _MAX_MANIFEST_BYTES:
                return None
            try:
                mdata = _read_bounded(os.path.join(src_dir, mfile), _MAX_MANIFEST_BYTES)
            except OSError:
                return None
            parsed = _loads_utf8_json(mdata) if mdata else None
            if not _is_valid_triton_metadata(parsed, bases, expected_stem=stem):
                return None
            assert isinstance(parsed, dict)
            target_obj = parsed["target"]
            assert isinstance(target_obj, dict)
            ext = _BACKEND_BINARY_EXT[str(target_obj["backend"])]
            binary_files.add(f"{stem}{ext}")
            link_names.update(bases)
            rewritten_groups[gname] = json.dumps({"child_paths": rewritten}).encode()
    else:
        if not others or any(not n.endswith(_ELF_SUFFIXES) for n in others):
            return None
        link_names = others
        binary_files = others

    manifest_total = sum(len(b) for b in rewritten_groups.values())
    if manifest_total > _MAX_MANIFEST_BYTES:
        return None
    payload_total = sum(reg_sizes[fname] for fname in link_names)
    if max_entry_bytes > 0 and manifest_total + payload_total > max_entry_bytes:
        return None

    for fname in link_names:
        if fname.endswith(".json"):
            continue
        try:
            data = _read_bounded(os.path.join(src_dir, fname), max_entry_bytes or reg_sizes[fname])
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
    return link_names, rewritten_groups


def _link_from_plan(
    src_dir: str,
    dst_root: str,
    dst_name: str,
    link_names: set[str],
    rewritten_groups: Mapping[str, bytes],
) -> str:
    """Install ``dst_root/dst_name`` by hard-linking ``link_names`` and writing groups.

    Returns ``"linked"``, ``"present"``, ``"emlink"``, or ``"no_hardlink"``.
    """
    dst = os.path.join(dst_root, dst_name)
    tmp = os.path.join(dst_root, f".trtllm.{socket.gethostname()}.{os.getpid()}.{uuid.uuid4().hex}")
    os.makedirs(tmp)
    try:
        for fname in link_names:
            try:
                os.link(os.path.join(src_dir, fname), os.path.join(tmp, fname))
            except OSError as exc:
                if exc.errno == errno.EMLINK:
                    return "emlink"
                if exc.errno in _HARDLINK_FS_UNSUPPORTED_ERRNOS:
                    return "no_hardlink"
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


def _promote_slot_to_pool(
    slot_dir: str,
    pool_root: str,
    pool_name: str,
    used_after_slot: int,
    max_bytes: int,
    free_space_reserve_bytes: int,
) -> str | None:
    """Hard-link an already-installed worker slot entry into ``pool_root/pool_name``.

    Runs under the admission lock. Never invalidates ``slot_dir`` on failure.
    Returns ``"no_hardlink"`` if the filesystem does not support hard links.
    """
    pool_dir = os.path.join(pool_root, pool_name)
    if os.path.isdir(pool_dir):
        return None
    plan = _prepare_link_plan(slot_dir, pool_dir)
    if plan is None:
        return None
    link_names, pool_groups = plan
    pool_manifest_bytes = sum(len(b) for b in pool_groups.values())
    if max_bytes > 0 and used_after_slot + pool_manifest_bytes > max_bytes:
        return None
    if not _has_free_space(pool_root, pool_manifest_bytes, free_space_reserve_bytes):
        return None
    try:
        res = _link_from_plan(slot_dir, pool_root, pool_name, link_names, pool_groups)
    except OSError as exc:
        if exc.errno in (errno.ENOSPC, errno.EDQUOT):
            raise
        return None
    return "no_hardlink" if res == "no_hardlink" else None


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

    When ``pool_root`` is set, coordinates all admissions under one node lock, installs
    cold misses into ``dst_root`` first, and promotes them by hard link into ``pool_root``.
    Total unique bytes across ``pool_root`` and managed local Triton slots stay within
    ``max_bytes``.
    """
    t0 = time.monotonic()
    deadline = t0 + time_cap_s
    stats: dict[str, int] = {"copied": 0, "present": 0, YOUNG: 0, INCOMPLETE: 0, INVALID: 0}
    src_real_root = os.path.realpath(src_root)
    try:
        keys = sorted(os.listdir(src_real_root))
    except OSError:
        stats["missing"] = 1
        return stats
    if time.monotonic() > deadline:
        stats["time_capped"] = 1
        return stats
    now = time.time() if now is None else now

    lock_path: str | None = None
    if pool_root is not None:
        lock_base = budget_root if budget_root is not None else os.path.dirname(pool_root)
        lock_path = os.path.join(lock_base, _SEED_LOCK_FILE)
        try:
            pool_root = _ensure_private_dir(pool_root)
        except OSError as exc:
            if exc.errno in (errno.ENOSPC, errno.EDQUOT):
                stats["disk_full"] = 1
            else:
                stats["seed_unavailable"] = 1
            return stats
        _sweep_pool_temps_if_uncontended(pool_root, lock_path, now, deadline=deadline)
        if time.monotonic() > deadline:
            stats["time_capped"] = 1
            return stats

    hardlink_supported = pool_root is not None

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
        if free_space_reserve_bytes > 0 and not _has_free_space(
            dst_root, 0, free_space_reserve_bytes
        ):
            stats["disk_low"] = 1
            break

        src = os.path.join(src_real_root, key)
        try:
            st = os.lstat(src)
            if stat.S_ISLNK(st.st_mode):
                stats[INVALID] += 1
                continue
            if not stat.S_ISDIR(st.st_mode):
                continue

            pool_name: str | None = None
            expected_child_stats: dict[str, os.stat_result] | None = None
            if pool_root is not None:
                pool_name, expected_child_stats = _pool_entry_name(key, src_real_root, src, st)
            pool_dir = (
                os.path.join(pool_root, pool_name)
                if (pool_root is not None and pool_name is not None)
                else None
            )

            # Check warm pool hit and preliminary cold read budget under the same lock so a
            # peer promotion cannot sit between pool lookup and byte accounting.
            read_budget: int | None = None
            handled_in_lock = False
            stop_in_lock = False
            pre_lock_ctx = (
                _pool_lock(lock_path, deadline=deadline)
                if lock_path is not None
                else contextlib.nullcontext()
            )
            with pre_lock_ctx:
                if (
                    pool_root is not None
                    and pool_dir is not None
                    and hardlink_supported
                    and os.path.isdir(pool_dir)
                ):
                    plan = _prepare_link_plan(pool_dir, dst)
                    if plan is not None:
                        link_names, slot_groups = plan
                        manifest_bytes = sum(len(b) for b in slot_groups.values())
                        used = _node_cache_bytes(
                            pool_root, dst_root, budget_root, deadline=deadline
                        )
                        if not isinstance(used, int):
                            if used == _INVENTORY_VANISHED:
                                handled_in_lock = True
                            else:
                                stats[
                                    "time_capped"
                                    if used == _INVENTORY_TIMEOUT
                                    else "seed_unavailable"
                                ] = 1
                                stop_in_lock = True
                        elif max_bytes > 0 and used + manifest_bytes > max_bytes:
                            stats["budget_capped"] = 1
                            handled_in_lock = True
                        elif not _has_free_space(
                            dst_root, manifest_bytes, free_space_reserve_bytes
                        ):
                            stats["disk_low"] = 1
                            stop_in_lock = True
                        else:
                            res = _link_from_plan(pool_dir, dst_root, key, link_names, slot_groups)
                            if res == "linked":
                                stats["copied"] += 1
                                stats["linked"] = stats.get("linked", 0) + 1
                                handled_in_lock = True
                            elif res == "present":
                                stats["present"] += 1
                                handled_in_lock = True
                            elif res == "no_hardlink":
                                hardlink_supported = False
                if not handled_in_lock and not stop_in_lock and max_bytes > 0:
                    est_used = _node_cache_bytes(
                        pool_root, dst_root, budget_root, deadline=deadline
                    )
                    if not isinstance(est_used, int):
                        if est_used == _INVENTORY_VANISHED:
                            handled_in_lock = True
                        else:
                            stats[
                                "time_capped"
                                if est_used == _INVENTORY_TIMEOUT
                                else "seed_unavailable"
                            ] = 1
                            stop_in_lock = True
                    else:
                        reclaim_est = (
                            sum(sz for _, sz in _unlinked_old_pool_gens(pool_root, key, pool_name))
                            if (pool_root is not None and pool_name is not None)
                            else 0
                        )
                        read_budget = max(0, max_bytes - est_used + reclaim_est)
                        if read_budget == 0:
                            stats["budget_capped"] = 1
                            handled_in_lock = True
            if stop_in_lock:
                break
            if handled_in_lock:
                continue

            entry = _read_entry(
                src,
                dst,
                min_age_s=min_age_s,
                now=now,
                budget_bytes=read_budget,
                expected_dir_st=st if pool_root is not None else None,
                expected_child_stats=expected_child_stats,
            )
            if entry == _OVER_BUDGET:
                stats["budget_capped"] = 1
                continue
            if entry == _CHANGED:
                stats[INCOMPLETE] += 1
                continue
            if not isinstance(entry, dict):
                stats[entry] += 1
                continue

            entry_bytes = sum(len(data) for data in entry.values())
            lock_ctx = (
                _pool_lock(lock_path, deadline=deadline)
                if lock_path is not None
                else contextlib.nullcontext()
            )
            try:
                stop_loop = False
                skip_key = False
                with lock_ctx:
                    # Recheck whether a peer promoted this exact generation while we read src.
                    if (
                        pool_root is not None
                        and pool_dir is not None
                        and hardlink_supported
                        and os.path.isdir(pool_dir)
                    ):
                        plan = _prepare_link_plan(pool_dir, dst)
                        if plan is not None:
                            link_names, slot_groups = plan
                            manifest_bytes = sum(len(b) for b in slot_groups.values())
                            used = _node_cache_bytes(
                                pool_root, dst_root, budget_root, deadline=deadline
                            )
                            if not isinstance(used, int):
                                if used == _INVENTORY_VANISHED:
                                    skip_key = True
                                else:
                                    stats[
                                        "time_capped"
                                        if used == _INVENTORY_TIMEOUT
                                        else "seed_unavailable"
                                    ] = 1
                                    stop_loop = True
                            elif max_bytes > 0 and used + manifest_bytes > max_bytes:
                                stats["budget_capped"] = 1
                                skip_key = True
                            elif not _has_free_space(
                                dst_root, manifest_bytes, free_space_reserve_bytes
                            ):
                                stats["disk_low"] = 1
                                stop_loop = True
                            else:
                                res = _link_from_plan(
                                    pool_dir, dst_root, key, link_names, slot_groups
                                )
                                if res == "linked":
                                    stats["copied"] += 1
                                    stats["linked"] = stats.get("linked", 0) + 1
                                    skip_key = True
                                elif res == "present":
                                    stats["present"] += 1
                                    skip_key = True
                                elif res == "no_hardlink":
                                    hardlink_supported = False
                            if stop_loop:
                                break
                            if skip_key:
                                continue

                    used = _node_cache_bytes(pool_root, dst_root, budget_root, deadline=deadline)
                    if not isinstance(used, int):
                        if used == _INVENTORY_VANISHED:
                            continue
                        stats[
                            "time_capped" if used == _INVENTORY_TIMEOUT else "seed_unavailable"
                        ] = 1
                        break

                    if max_bytes > 0 and used + entry_bytes > max_bytes:
                        # Retire unlinked older pool generations of this key only if that makes room.
                        old_gens = (
                            _unlinked_old_pool_gens(pool_root, key, pool_name)
                            if (pool_root is not None and pool_name is not None)
                            else []
                        )
                        reclaim = sum(sz for _, sz in old_gens)
                        if old_gens and used - reclaim + entry_bytes <= max_bytes:
                            assert pool_root is not None
                            _retire_pool_dirs(pool_root, old_gens)
                            used = _node_cache_bytes(
                                pool_root, dst_root, budget_root, deadline=deadline
                            )
                            if not isinstance(used, int):
                                if used == _INVENTORY_VANISHED:
                                    continue
                                stats[
                                    "time_capped"
                                    if used == _INVENTORY_TIMEOUT
                                    else "seed_unavailable"
                                ] = 1
                                break
                        if used + entry_bytes > max_bytes:
                            stats["budget_capped"] = 1
                            continue

                    if not _has_free_space(dst_root, entry_bytes, free_space_reserve_bytes):
                        stats["disk_low"] = 1
                        break

                    # Install the worker's own copy first, then promote by hard link into pool.
                    if _install_entry(entry, dst_root, key):
                        stats["copied"] += 1
                        used += entry_bytes
                        if pool_root is not None and pool_name is not None and hardlink_supported:
                            promo = _promote_slot_to_pool(
                                dst,
                                pool_root,
                                pool_name,
                                used,
                                max_bytes,
                                free_space_reserve_bytes,
                            )
                            if promo == "no_hardlink":
                                hardlink_supported = False
                            elif os.path.isdir(os.path.join(pool_root, pool_name)):
                                stats["linked"] = stats.get("linked", 0) + 1
                    else:
                        stats["present"] += 1
            finally:
                entry = None
        except _SeedDeadlineError:
            stats["time_capped"] = 1
            break
        except _SeedLockError as err:
            if err.exc.errno in (errno.ENOSPC, errno.EDQUOT):
                stats["disk_full"] = 1
            else:
                stats["seed_unavailable"] = 1
            break
        except OSError as exc:
            if exc.errno in (errno.ENOSPC, errno.EDQUOT):
                stats["disk_full"] = 1
                break
            stats[INVALID] += 1
    return stats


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


def _anchor_matches(pinned_anchor: _Anchor | None) -> bool:
    """Return True when ``pinned_anchor`` still resolves to the exact ``(st_dev, st_ino)`` bound at setup."""
    if pinned_anchor is None:
        return True
    anchor_path, expected_id = pinned_anchor
    try:
        st = os.stat(os.path.join(anchor_path, "."))
    except OSError:
        return False
    return (st.st_dev, st.st_ino) == expected_id


def _promote_anchor_to_target(anchor_ref: list[_Anchor | None] | None, target_root: str) -> bool:
    """Promote a parent anchor to ``target_root``'s own ``(st_dev, st_ino)`` once created.

    Returns False if ``target_root`` is a symlink or replaced while promoting.
    """
    if not anchor_ref or anchor_ref[0] is None:
        return True
    if not _anchor_matches(anchor_ref[0]):
        return False
    anchor_path, _ = anchor_ref[0]
    if anchor_path == target_root:
        return True
    try:
        lst = os.lstat(target_root)
    except FileNotFoundError:
        return True
    except OSError:
        return False
    if not stat.S_ISDIR(lst.st_mode):
        return False
    anchor_ref[0] = (target_root, (lst.st_dev, lst.st_ino))
    return True


def _strip_trailing_dots(path: str) -> str:
    cur = path.rstrip(os.sep) or os.sep
    while True:
        parent, tail = os.path.split(cur)
        if tail != "." or parent == cur:
            return cur
        cur = parent.rstrip(os.sep) or os.sep


def _alias_matches_target(
    child_root: str,
    target_root: str,
    *,
    require_leaf: bool,
    pinned_anchor: _Anchor | None = None,
) -> bool:
    """Verify ``child_root`` resolves to the same directory (or existing ancestor) as ``target_root``."""
    if not _anchor_matches(pinned_anchor):
        return False
    c = _strip_trailing_dots(child_root)
    t = _strip_trailing_dots(target_root)
    while True:
        try:
            return os.path.samefile(os.path.join(c, "."), os.path.join(t, "."))
        except FileNotFoundError:
            if require_leaf or os.path.lexists(t):
                return False
            c_parent, c_tail = os.path.split(c)
            t_parent, t_tail = os.path.split(t)
            if c_parent == c or t_parent == t or not c_tail or c_tail != t_tail or c_tail == "..":
                return False
            c = _strip_trailing_dots(c_parent)
            t = _strip_trailing_dots(t_parent)
        except OSError:
            return False


def _publish_pass(
    local_root: str,
    target_root: str,
    done: set[str],
    settle_s: float = PUBLISH_SETTLE_S,
    now: float | None = None,
    failures: dict[str, int] | None = None,
    empty_dst_min_age_s: float = SEED_MIN_AGE_S,
    skip_markers: dict[str, _StartupMarker | None] | None = None,
    invalid_markers: dict[str, _KeyMarker] | None = None,
    manifest_root: str | None = None,
    pinned_anchor: list[_Anchor | None] | None = None,
) -> int:
    """Publish complete local entries that ``target_root`` lacks and return the count added.

    Performs filesystem I/O against ``target_root`` while serializing ``manifest_root`` into
    group ``child_paths`` when the alias and pinned backing identity still match.
    Streams one candidate key at a time in random order.
    Raises target-wide ``OSError`` codes (``EROFS``, ``EACCES``).
    """
    child_root = target_root if manifest_root is None else manifest_root
    check_alias = child_root != target_root
    cur_anchor = pinned_anchor[0] if pinned_anchor else None
    if not _anchor_matches(cur_anchor):
        return 0
    if check_alias and not _alias_matches_target(
        child_root, target_root, require_leaf=False, pinned_anchor=cur_anchor
    ):
        return 0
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
    for key in candidates:
        cur_anchor = pinned_anchor[0] if pinned_anchor else None
        if not _anchor_matches(cur_anchor):
            break
        if check_alias and not _alias_matches_target(
            child_root, target_root, require_leaf=False, pinned_anchor=cur_anchor
        ):
            break
        src = os.path.join(local_root, key)
        dst = os.path.join(target_root, key)
        manifest_dst = os.path.join(child_root, key)
        pre_sig: _KeyMarker | None = None
        try:
            st = os.lstat(src)
            if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
                continue
            if skip_markers is not None and key in skip_markers:
                saved = skip_markers[key]
                if saved is None:
                    continue  # Unclassified pre-existing key stays suppressed for this launch.
                cur_marker = _key_completion_marker(src)
                if cur_marker is None:
                    continue
                saved_groups, saved_elfs = saved
                cur_groups, cur_elfs = cur_marker
                if cur_groups:
                    if saved_groups and cur_groups == saved_groups:
                        continue
                elif cur_elfs:
                    if saved_elfs and set(cur_elfs) <= set(saved_elfs):
                        continue
            if invalid_markers is not None:
                pre_sig = _key_dir_sig(src)
                if pre_sig is not None and invalid_markers.get(key) == pre_sig:
                    continue

            dst_state = _dst_state(dst)
            if dst_state == _DST_OCCUPIED:
                done.add(key)
                if invalid_markers is not None:
                    invalid_markers.pop(key, None)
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
            entry = _read_entry(src, manifest_dst, min_age_s=settle_s, now=now)
        except OSError:
            continue
        if entry in (YOUNG, INCOMPLETE):
            continue
        if entry == _CHANGED:
            # Observed a referenced file swap mid-read; leave this key private for this launch.
            done.add(key)
            continue
        if not isinstance(entry, dict):
            if invalid_markers is None:
                done.add(key)
            elif pre_sig is not None and _key_dir_sig(src) == pre_sig:
                invalid_markers[key] = pre_sig
            continue
        cur_anchor = pinned_anchor[0] if pinned_anchor else None
        if not _anchor_matches(cur_anchor):
            break
        if check_alias and not _alias_matches_target(
            child_root, target_root, require_leaf=False, pinned_anchor=cur_anchor
        ):
            break
        try:
            try:
                if check_alias:
                    os.makedirs(target_root, exist_ok=True)
                    if not _alias_matches_target(
                        child_root, target_root, require_leaf=True, pinned_anchor=cur_anchor
                    ):
                        break
                    if not _promote_anchor_to_target(pinned_anchor, target_root):
                        break
                else:
                    if not _promote_anchor_to_target(pinned_anchor, target_root):
                        break
                installed = _install_entry(entry, target_root, key)
                _promote_anchor_to_target(pinned_anchor, target_root)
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
        if invalid_markers is not None:
            invalid_markers.pop(key, None)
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
        # Return immediately after the timed join; never write synchronously to a blocked stderr.
        handle.thread.join(timeout=PUBLISH_FLUSH_TIMEOUT_S)


def _atexit_release_publisher() -> None:
    release_publisher(flush=True)


def _start_publisher(
    local_root: str,
    target_root: str,
    every_s: float,
    initial_skip_markers: dict[str, _StartupMarker | None] | None = None,
    manifest_root: str | None = None,
    pinned_anchor: _Anchor | None = None,
) -> bool:
    """Start the background publisher thread; return False if one already runs.

    Raises ``RuntimeError`` when thread creation fails.
    """
    global _publisher, _atexit_registered, _at_fork_registered
    child_root = target_root if manifest_root is None else manifest_root
    anchor_ref: list[_Anchor | None] = [pinned_anchor]
    with _publisher_guard:
        if _publisher is not None:
            return False
        stop = threading.Event()
        done: set[str] = set()
        skip_markers: dict[str, _StartupMarker | None] = (
            dict(initial_skip_markers) if initial_skip_markers else {}
        )
        failures: dict[str, int] = {}

        def run() -> None:
            total = 0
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
                        skip_markers=skip_markers,
                        invalid_markers=handle.invalid_markers,
                        manifest_root=child_root,
                        pinned_anchor=anchor_ref,
                    )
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
            manifest_root=child_root,
            done=done,
            skip_markers=skip_markers,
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
    """Return the configured absolute ``<shared_root>/triton`` path without collapsing symlinks."""
    expanded = os.path.expanduser(shared_root)
    base = expanded if os.path.isabs(expanded) else os.path.join(os.getcwd(), expanded)
    return os.path.join(base, "triton")


def _resolve_backing_triton_dir(configured: str) -> tuple[str, _Anchor]:
    """Bind the deepest existing traversable ancestor of ``configured`` and its ``(dev, ino)``.

    Skips standalone ``.`` components while refusing to pop ``..`` or a dangling symlink
    past a missing component.
    """
    cur = _strip_trailing_dots(configured)
    suffix: list[str] = []
    while True:
        try:
            st = os.stat(cur)
        except FileNotFoundError:
            if os.path.islink(cur):
                raise
            parent, tail = os.path.split(cur)
            if parent == cur or not tail or tail == "..":
                raise
            suffix.append(tail)
            cur = _strip_trailing_dots(parent)
        else:
            if not stat.S_ISDIR(st.st_mode):
                raise NotADirectoryError(errno.ENOTDIR, "not a directory", cur)
            real_anc = os.path.realpath(cur)
            backing = os.path.join(real_anc, *reversed(suffix)) if suffix else real_anc
            return backing, (real_anc, (st.st_dev, st.st_ino))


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
    shared_manifest_root: str | None = None
    shared_backing_root: str | None = None
    shared_anchor: tuple[str, tuple[int, int]] | None = None
    if shared_root and local_triton:
        try:
            candidate = _resolve_shared_triton_dir(shared_root)
            backing, anchor = _resolve_backing_triton_dir(candidate)
        except OSError as exc:
            _log(
                f"WARNING: cannot resolve {_UNIFIED_CACHE_ROOT_ENV}={shared_root!r} ({exc!r}); "
                "skipping shared Triton cache sync"
            )
        else:
            if backing != os.path.realpath(local_triton):
                shared_manifest_root = candidate
                shared_backing_root = backing
                shared_anchor = anchor

    if (
        shared_backing_root is not None
        and shared_manifest_root is not None
        and local_triton is not None
    ):
        seed_deadline = t0 + SEED_TIME_CAP_S
        stats = _seed(
            shared_backing_root,
            local_triton,
            min_age_s=SEED_MIN_AGE_S,
            time_cap_s=SEED_TIME_CAP_S,
            free_space_reserve_bytes=SEED_FREE_SPACE_RESERVE_BYTES,
            pool_root=os.path.join(root, _SEED_POOL_DIR),
            budget_root=root,
            max_bytes=SEED_MAX_BYTES,
        )
        initial_markers = _startup_key_markers(local_triton, deadline=seed_deadline)
        if env is not os.environ:
            publish_msg = "skipped (custom env)"
        elif initial_markers is None:
            publish_msg = "disabled (startup inventory failed)"
        else:
            try:
                started = _start_publisher(
                    local_triton,
                    shared_backing_root,
                    PUBLISH_EVERY_S,
                    initial_skip_markers=initial_markers,
                    manifest_root=shared_manifest_root,
                    pinned_anchor=shared_anchor,
                )
            except RuntimeError as exc:
                publish_msg = f"disabled (thread failed to start: {exc!r})"
            else:
                if started:
                    publish_msg = f"{shared_manifest_root} every {PUBLISH_EVERY_S:g}s"
                else:
                    publish_msg = "disabled (already running)"
        _log(
            f"{os.path.basename(workspace)} on {socket.gethostname()}: "
            f"seed {shared_manifest_root} {stats}; publish {publish_msg}; {time.monotonic() - t0:.2f}s"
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
