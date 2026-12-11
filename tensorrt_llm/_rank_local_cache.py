# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Rank-private Triton and Inductor compile caches (opt-in: ``TLLM_RANK_LOCAL_CACHE=1``).

Multi-node launches sharing ``TRTLLM_CACHE_DIR`` on a network filesystem can race on
concurrent Triton/Inductor cache writes and observe truncated JSON/cubin files. When opted in,
each rank uses node-local directories under
``${TLLM_RANK_LOCAL_CACHE_BASE:-/tmp/trtllm_rank_cache}/<job>.<step>/r<procid>/{triton,inductor}``,
seeds validated settled entries from the shared Triton cache (or ``TLLM_RANK_LOCAL_CACHE_SEED``;
``=0`` disables), and lets local rank 0 write-once publish new entries back.

Stdlib-only: called from ``tensorrt_llm._bootstrap`` before ``import torch``.
"""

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

DEFAULT_BASE = "/tmp/trtllm_rank_cache"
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


def enabled(env=None) -> bool:
    env = os.environ if env is None else env
    return (env.get(SWITCH_ENV) or "0").strip() not in ("", "0")


def _log(msg: str) -> None:
    try:
        sys.stderr.write(f"[rank-local-cache] {msg}\n")
        sys.stderr.flush()
    except OSError:
        pass


def rank_identity(env=None):
    """Return ``(namespace, name, local_id)`` naming this process's private directory."""
    env = os.environ if env is None else env
    procid = env.get("SLURM_PROCID", "")
    if procid.isdigit():
        job = env.get("SLURM_JOB_ID") or env.get("SLURM_JOBID") or "nojob"
        step = env.get("SLURM_STEP_ID") or env.get("SLURM_STEPID") or "nostep"
        return f"{job}.{step}", f"r{procid}", env.get("SLURM_LOCALID", "")
    return "nojob", f"p{os.getpid()}", ""


def shared_triton_dir(env=None):
    """The Triton directory this process would use without the switch (None: Triton's default)."""
    env = os.environ if env is None else env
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


def elf_complete(data: bytes) -> bool:
    """True if the ELF header, header tables, and every non-NOBITS section lie within ``data``."""
    if len(data) < 52 or data[:4] != b"\x7fELF" or data[5] not in (1, 2):
        return False
    end = "<" if data[5] == 1 else ">"
    try:
        if data[4] == 2:  # ELF64
            if len(data) < 64:
                return False
            phoff, shoff = struct.unpack_from(end + "QQ", data, 32)
            phentsize, phnum, shentsize, shnum = struct.unpack_from(end + "HHHH", data, 54)
            sh_fmt = end + "IIQQQQ"
        elif data[4] == 1:  # ELF32
            phoff, shoff = struct.unpack_from(end + "II", data, 28)
            phentsize, phnum, shentsize, shnum = struct.unpack_from(end + "HHHH", data, 42)
            sh_fmt = end + "IIIIII"
        else:
            return False
        size = len(data)
        if phnum and phoff + phentsize * phnum > size:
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
    """Validate one entry's files and rewrite group ``child_paths`` to ``dst_dir``."""
    if not files:
        return INVALID
    out = dict(files)
    groups = [n for n in files if n.startswith(_GROUP_PREFIX) and n.endswith(".json")]
    for name, data in files.items():
        if not data:
            return INVALID
        if name in groups:
            try:
                grp = json.loads(data)
            except ValueError:
                return INVALID
            children = grp.get("child_paths") if isinstance(grp, dict) else None
            if not isinstance(children, dict) or not children:
                return INVALID
            rewritten = {}
            for child, path in children.items():
                base = os.path.basename(str(path))
                if base not in files:
                    return INCOMPLETE
                rewritten[child] = os.path.join(dst_dir, base)
            out[name] = json.dumps({"child_paths": rewritten}).encode()
        elif name.endswith(".json"):
            try:
                json.loads(data)
            except ValueError:
                return INVALID
        elif name.endswith(_ELF_SUFFIXES):
            if not elf_complete(data):
                return INVALID
    # A kernel entry is complete only once Triton writes its group file; ELF-only entries have none.
    if not groups and any(not n.endswith(_ELF_SUFFIXES) for n in files):
        return INCOMPLETE
    return out


def read_entry(src_dir: str, dst_dir: str, min_age_s: float = 0.0, now=None):
    """Read and validate the entry in ``src_dir`` for installation at ``dst_dir``."""
    files = {}
    newest = 0.0
    for name in os.listdir(src_dir):
        if name.startswith(_SKIP_PREFIXES):
            continue
        path = os.path.join(src_dir, name)
        st = os.stat(path)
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
    """Write ``files`` to ``dst_root/key`` via atomic rename; False if key already exists."""
    tmp = os.path.join(dst_root, f".trtllm.{socket.gethostname()}.{os.getpid()}.{uuid.uuid4().hex}")
    os.makedirs(tmp)
    try:
        for name, data in files.items():
            with open(os.path.join(tmp, name), "wb") as f:
                f.write(data)
        try:
            os.rename(tmp, os.path.join(dst_root, key))
        except OSError:
            return False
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
            if not os.path.isdir(src):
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
            if not os.path.isdir(src):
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
    if os.environ.get(DIR_ENV) or not enabled():
        return
    t0 = time.monotonic()
    try:
        namespace, name, local_id = rank_identity()
        base = os.path.abspath(os.path.expanduser(os.environ.get(BASE_ENV) or DEFAULT_BASE))
        root = os.path.join(base, namespace, name)
        triton_dir = os.path.join(root, "triton")
        inductor_dir = os.path.join(root, "inductor")
        os.makedirs(triton_dir, exist_ok=True)
        os.makedirs(inductor_dir, exist_ok=True)
    except OSError as exc:
        _log(
            f"ERROR: cannot create private cache directories ({exc!r}); "
            "keeping shared Triton/Inductor caches"
        )
        return

    shared = shared_triton_dir()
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

    os.environ["TRITON_CACHE_DIR"] = triton_dir
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = inductor_dir
    os.environ[DIR_ENV] = root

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
