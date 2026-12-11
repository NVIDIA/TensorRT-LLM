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
``TORCHINDUCTOR_CACHE_DIR`` with per-rank node-local directories under
``${TLLM_RANK_LOCAL_CACHE_BASE:-/tmp/trtllm_rank_cache_<uid>}/<namespace>/<rank>/{triton,inductor}``,
seeds validated settled entries from the shared Triton cache (or ``TLLM_RANK_LOCAL_CACHE_SEED``;
``=0`` disables), and lets local rank 0 write-once publish new entries back.

Stdlib-only: called from ``tensorrt_llm._bootstrap`` before ``import torch``.
"""

import errno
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

SWITCH_ENV = "TLLM_RANK_LOCAL_CACHE"
BASE_ENV = "TLLM_RANK_LOCAL_CACHE_BASE"
SEED_ENV = "TLLM_RANK_LOCAL_CACHE_SEED"
DIR_ENV = "TLLM_RANK_LOCAL_CACHE_DIR"
IDENTITY_ENV = "TLLM_RANK_LOCAL_CACHE_IDENTITY"
SHARED_TRITON_ENV = "TLLM_RANK_LOCAL_CACHE_SHARED_TRITON"

SEED_MIN_AGE_S = 60.0
PUBLISH_EVERY_S = 60.0
PUBLISH_FOR_S = 2700.0
SEED_TIME_CAP_S = 300.0
PUBLISH_SETTLE_S = 5.0

# Skip our own temp dirs (".trtllm.*") and Triton/TritonBundler in-flight temp dirs ("tmp.*").
_SKIP_PREFIXES = (".", "tmp.")
_ELF_SUFFIXES = (".cubin", ".so", ".hsaco")
_GROUP_PREFIX = "__grp__"
_SHT_NOBITS = 8

YOUNG = "young"
INCOMPLETE = "incomplete"
INVALID = "invalid"

_publisher_thread = None


def default_base_dir() -> str:
    """Per-user default node-local root so accounts on a shared host never collide."""
    return os.path.join("/tmp", f"trtllm_rank_cache_{os.getuid()}")


def enabled(env=None) -> bool:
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


def _launcher_namespace(env, fallback: str) -> str:
    pmix_ns = env.get("PMIX_NAMESPACE", "")
    if pmix_ns:
        return _safe_namespace(pmix_ns)
    job = env.get("SLURM_JOB_ID") or env.get("SLURM_JOBID")
    if job:
        step = env.get("SLURM_STEP_ID") or env.get("SLURM_STEPID") or "nostep"
        return _safe_namespace(f"{job}.{step}")
    return fallback


def rank_identity(env=None):
    """Return ``(namespace, name, local_id, launcher_key)`` naming this process's private dir.

    MPI rank variables take precedence over ``SLURM_PROCID`` so multiple workers spawned inside
    one Slurm task (e.g. ``MPIPoolExecutor``) receive distinct directories. ``launcher_key`` is
    stable across compiler subprocesses spawned by the same rank and changes when a new MPI rank
    is launched.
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


def shared_triton_dir(env=None):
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


def _resolve(value, default):
    """Unset or '1': default directory; '0': off; anything else: that directory."""
    if value is None or value.strip() in ("", "1"):
        return default
    if value.strip() == "0":
        return None
    return os.path.abspath(os.path.expanduser(value.strip()))


def _is_private_dir(path: str) -> bool:
    """True if ``path`` is a real directory (not a symlink) owned by this user and not group/world-writable."""
    try:
        info = os.lstat(path)
    except OSError:
        return False
    return stat.S_ISDIR(info.st_mode) and info.st_uid == os.getuid() and not (info.st_mode & 0o022)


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


def validate_entry(files: dict, dst_dir: str):
    """Validate one entry's files and rewrite group ``child_paths`` to ``dst_dir``.

    Kernel group manifests must reference both a valid metadata JSON dict and at least one
    compiled GPU binary (``.cubin`` / ``.so`` / ``.hsaco``); unreferenced extra files are dropped.
    """
    if not files:
        return INVALID
    groups = [n for n in files if n.startswith(_GROUP_PREFIX) and n.endswith(".json")]
    if groups:
        out = {}
        referenced = set()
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
            rewritten = {}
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


def read_entry(src_dir: str, dst_dir: str, min_age_s: float = 0.0, now=None):
    """Read and validate the entry in ``src_dir`` for installation at ``dst_dir``."""
    if not stat.S_ISDIR(os.lstat(src_dir).st_mode):
        return INVALID
    files = {}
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


def install_entry(files: dict, dst_root: str, key: str) -> bool:
    """Write ``files`` to ``dst_root/key`` via atomic rename; False if key already exists.

    Re-raises non-collision ``OSError`` failures so callers do not mistake I/O errors for a
    competing writer's successful install.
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
            if exc.errno in (errno.EEXIST, errno.ENOTEMPTY) or os.path.exists(dst):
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
    now=None,
) -> dict:
    """Copy complete, settled, valid entries from ``src_root`` that ``dst_root`` lacks."""
    stats = {"copied": 0, "present": 0, YOUNG: 0, INCOMPLETE: 0, INVALID: 0}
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


def publish_pass(
    local_root: str, target_root: str, done: set, settle_s: float = PUBLISH_SETTLE_S, now=None
) -> int:
    """Write-once publish complete local entries ``target_root`` lacks; returns count added."""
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
            if os.path.exists(dst):
                done.add(key)
                continue
            entry = read_entry(src, dst, min_age_s=settle_s, now=now)
            if entry in (YOUNG, INCOMPLETE):
                continue
            if isinstance(entry, dict) and install_entry(entry, target_root, key):
                published += 1
        except OSError:
            continue
        done.add(key)
    return published


def _start_publisher(local_root: str, target_root: str, every_s: float, for_s: float) -> None:
    global _publisher_thread
    if _publisher_thread is not None:
        return

    def run():
        done = set()
        total = 0
        deadline = time.monotonic() + for_s
        while True:
            time.sleep(every_s)
            try:
                n = publish_pass(local_root, target_root, done, settle_s=PUBLISH_SETTLE_S)
            except OSError as exc:
                _log(f"publish pass to {target_root} failed: {exc!r}")
                n = 0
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
    if os.environ.get(DIR_ENV) and os.environ.get(IDENTITY_ENV) == launcher_key:
        return  # same rank (e.g. Inductor compile subprocess): keep inherited private dirs
    t0 = time.monotonic()
    shared = shared_triton_dir()
    try:
        raw_base = os.environ.get(BASE_ENV)
        base = os.path.abspath(os.path.expanduser(raw_base)) if raw_base else default_base_dir()
        root = _ensure_private_tree(base, namespace, name)
        triton_dir = _ensure_private_tree(root, "triton")
        inductor_dir = _ensure_private_tree(root, "inductor")
    except OSError as exc:
        _log(
            f"ERROR: cannot prepare private cache directories ({exc!r}); "
            "keeping shared Triton/Inductor caches"
        )
        return

    seed_dir = _resolve(os.environ.get(SEED_ENV), shared)
    publish_dir = shared
    if seed_dir == triton_dir:
        seed_dir = None
    if publish_dir == triton_dir:
        publish_dir = None

    seed_msg = "off"
    if seed_dir:
        try:
            stats = seed(seed_dir, triton_dir, min_age_s=SEED_MIN_AGE_S)
            seed_msg = f"{seed_dir} {stats}"
        except OSError as exc:
            seed_msg = f"{seed_dir} failed ({exc!r}); starting cold"

    os.environ[SHARED_TRITON_ENV] = shared or ""
    os.environ["TRITON_CACHE_DIR"] = triton_dir
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = inductor_dir
    os.environ[DIR_ENV] = root
    os.environ[IDENTITY_ENV] = launcher_key

    publish_msg = "off"
    if publish_dir:
        if local_id == "0":
            every_s, for_s = PUBLISH_EVERY_S, PUBLISH_FOR_S
            try:
                _start_publisher(triton_dir, publish_dir, every_s, for_s)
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
