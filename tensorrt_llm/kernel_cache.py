#!/usr/bin/env python3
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
"""Reusable JIT kernel cache (``TRTLLM_KERNEL_CACHE_DIR``), shared between jobs through a store.

With ``TRTLLM_KERNEL_CACHE_DIR=<dir>``, each TensorRT-LLM process keeps the JIT kernels it builds
in ``<dir>`` and reuses the ones that earlier processes built there. :func:`configure`, which
``import tensorrt_llm`` runs before it imports ``torch``, points the caches of :data:`CACHES` into
``<dir>``, except those whose variables are already set. Each of these caches keys a kernel by what
the kernel was built from, or keeps it under a directory named after the rest
(:attr:`Cache.source_tree`). Another TensorRT-LLM version can therefore reuse ``<dir>`` at the same
path (some caches record absolute paths), given the same GPU architecture, CUDA version, Python ABI
and JIT library versions.

Run as a script, the module shares such directories between jobs through a store, which keeps one
pool of kernel units that jobs load and add to, whatever they run and on whichever node:
``<store>/layout-2/<architecture>-<Python ABI>/<cache>/<type key>/``. A unit is what one build
makes and a load copies whole (:func:`unit_key`), such as a Triton kernel's directory. The type key
names what the cache's own keys leave out (:attr:`Cache.pool_key`), so an upgrade of one library
starts afresh only the units of its caches.

* ``load`` replaces the directory with a copy of every unit of the pool's types for this node and
  prints ``warm:<name>``, where ``<name>`` is the newest run that added units of them. Without
  units, it leaves the directory empty and prints ``cold``. Either way, the directory is then one
  that ``load`` may replace again.
* ``store`` adds the units of the directory that the pool lacks, in a record of the job's own, and
  lists the units of the pool that the job read, which loads do not read. A unit that the load
  copied and that a prune removed since is added again only if the job read it. It removes
  nothing.
* ``prune`` removes from every type of the store the units that no job added or read in the last
  ``--keep-days`` days, unless another prune did so in the last hour or so. Nothing else removes
  units, so a store that no job prunes only grows.
* ``quarantine`` keeps later loads from using the units that the jobs of one run added.
* ``usage`` reports which of the files that ``load`` copied the processes read since, and which
  they added.

Jobs on any number of hosts can load, store and prune one store at the same time, without locks:

* A job writes each file of the pool under a temporary name, then links or renames it into place.
  Other jobs thus see all of the file or none of it. No file changes in place.
* An object keeps the contents of a file under their sha256 and is never replaced. Of the jobs
  that store the same contents at the same time, the first keeps its object.
* Each job writes records of its own, each after the objects that it names.
* Of the jobs that prune at the same time, one prunes a type. Two prunes of a type start an hour
  apart at least.
* A prune removes an object only when no record named it for a day (:data:`GRACE_SECONDS`). A load
  that read a record before a prune thus still finds the objects of the record.
* A load leaves out a unit that it cannot copy whole, and the processes then build it again.

Run the script as ``python3 -I <path of this file>``; ``python3 -m tensorrt_llm.kernel_cache`` also
works but imports TensorRT-LLM first. The module uses only the standard library.
"""

import argparse
import base64
import concurrent.futures
import csv
import dataclasses
import hashlib
import importlib.metadata
import json
import os
import re
import shutil
import socket
import stat
import subprocess  # nosec B404 - runs nvidia-smi with a fixed argv, no shell
import sys
import sysconfig
import threading
import time
import traceback
from collections.abc import Mapping, MutableMapping
from pathlib import Path, PurePosixPath
from typing import BinaryIO

#: Names the directory of the kernel cache.
KERNEL_CACHE_DIR_ENV = "TRTLLM_KERNEL_CACHE_DIR"
DEFAULT_KEEP_DAYS = 10.0
DEFAULT_MAX_BYTES = 16 << 30
#: Directory of the pool in the store; another layout of the pool would take another name.
LAYOUT = "layout-2"
#: Format of the records of units.
FORMAT = 1
#: Directories of a type of units: file contents by sha256, the records of the units that each job
#: added, the lists of the units of the pool that each job read, and the marks of quarantined
#: records. A load reads the records only.
OBJECTS = "objects"
UNITS = "units"
USES = "used"
QUARANTINE_DIR = "quarantined"
#: What a type key names, in the type's directory.
TYPE_KEY = "KEY.json"
#: When a job last added or read each unit of a type, in the type's directory (:func:`prune_pool`).
INDEX = "INDEX.json"
#: Seconds between the starts of two prunes of a type of units, at least.
PRUNE_INTERVAL = 3600.0
#: Seconds that an object stays in the pool after no record names it, as does an unfinished file
#: after its last change.
GRACE_SECONDS = 24 * 3600
#: Marks a kernel cache directory that ``load`` made, which a later ``load`` may replace.
MARKER = ".trtllm_kernel_cache.json"
#: Python distributions whose versions a type key can name (:attr:`Cache.pool_key`).
VERSIONED_DISTRIBUTIONS = (
    "torch",
    "triton",
    "flashinfer-python",
    "apache-tvm-ffi",
    "nvidia-cutlass-dsl",
    "nvidia-cutlass-dsl-libs-base",
)
#: mtime (2000-01-01) that a warm load gives the installed files of :attr:`Cache.ninja_sources`.
SOURCE_MTIME = 946684800
_SAFE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,199}")
#: Threads that copy the files of a load or a store, which mostly wait on the file system.
_COPY_WORKERS = 32
_CHUNK = 1 << 20


@dataclasses.dataclass(frozen=True)
class Cache:
    """A JIT cache that the kernel cache directory holds.

    Attributes:
        env: Environment variable that names the cache's directory.
        subdir: Directory of the cache in the kernel cache directory.
        source_tree: Directory of the ``tensorrt_llm`` package whose files the cache's key does not
            fully cover. The cache then lives under a directory named after a digest of those files
            (:func:`source_digests`), and the store keeps only that directory.
        exclude: Paths under ``subdir`` that the store does not keep.
        ninja_sources: Distributions whose installed files the cache's ninja builds compile. pip
            gives the files it installs the install time as mtime, which makes ninja rebuild every
            loaded output, so a warm load gives their files :data:`SOURCE_MTIME`. Each one is in
            :data:`VERSIONED_DISTRIBUTIONS`, so a loaded build was compiled from the same files.
        pool_key: What the type key of the cache's units names besides the GPU architecture, the
            Python ABI and the digest of ``source_tree``: ``"cuda"`` (the CUDA version),
            ``"driver"`` (the GPU driver version) or distributions of
            :data:`VERSIONED_DISTRIBUTIONS`.
        node_files: Names of files, at any depth, that describe the cache of one node rather than
            a kernel, which the store leaves out.
    """

    env: str
    subdir: str
    source_tree: str | None = None
    exclude: tuple[str, ...] = ()
    ninja_sources: tuple[str, ...] = ()
    pool_key: tuple[str, ...] = ("cuda",)
    node_files: tuple[str, ...] = ()


#: The caches of the kernel cache directory. Each one's key covers what the cached code was built
#: from, except where ``source_tree`` adds the rest.
CACHES = (
    # Key: traced MLIR, DSL build, compile options and arch. Its kernels/ directory keys a module's
    # kernels by the sources of that module's directory only, so it is left out.
    Cache(
        "TRTLLM_CUTE_DSL_CACHE_DIR",
        "trtllm_cute_dsl",
        exclude=("kernels",),
        pool_key=("cuda", "nvidia-cutlass-dsl", "nvidia-cutlass-dsl-libs-base"),
    ),
    # Key: kernel source and the sources it calls, Triton build, options and target.
    Cache("TRITON_CACHE_DIR", "triton", pool_key=("cuda", "triton")),
    # Keys: graph or generated source, torch version and configuration.
    Cache("TORCHINDUCTOR_CACHE_DIR", "inductor", pool_key=("cuda", "torch", "triton")),
    # Ninja builds of the sources of FlashInfer and TVM FFI, whose versions are in the type key;
    # CuTe DSL kernels keyed by their sources; downloaded cubins checked by sha256. The ranks of
    # trtllm-llmapi-launch and the workers of an MPI pool each lock a workspace of their own,
    # rank-<n>, in this directory, as they do in the one of TRTLLM_CACHE_DIR. flashinfer_jit.log
    # logs the builds of one node.
    Cache(
        "FLASHINFER_WORKSPACE_BASE",
        "flashinfer",
        ninja_sources=("flashinfer-python", "apache-tvm-ffi"),
        pool_key=("cuda", "torch", "flashinfer-python", "apache-tvm-ffi"),
        node_files=("flashinfer_jit.log",),
    ),
    # The CUDA driver's PTX cache, keyed by PTX, driver and GPU. .metadata holds the size of the
    # node's cache and .gclock locks its eviction.
    Cache("CUDA_CACHE_PATH", "cuda", pool_key=("driver",), node_files=(".metadata", ".gclock")),
    # Edits to the headers can keep a kernel's key.
    Cache("TRTLLM_GEN_JIT_CACHE_DIR", "trtllm_gen", source_tree="include/trtllm_gen_kernels"),
    # The key covers the deep_gemm headers, but the CUTLASS headers only by their version.
    Cache("DG_JIT_CACHE_DIR", "deep_gemm", source_tree="deep_gemm/include"),
)
_CACHE_BY_ENV = {cache.env: cache for cache in CACHES}

#: Cache variables of ``TRTLLM_CACHE_DIR`` (``tensorrt_llm._bootstrap``) that the kernel cache
#: directory does not hold, with the reason.
NOT_KEPT = {
    "TLLM_AUTOTUNER_CACHE_PATH": (
        "AutoTuner results: most tuned ops need every rank to pick the same tactic, and the nodes "
        "of a job load the store at different times"
    ),
    "TORCH_EXTENSIONS_DIR": "ninja rebuilds an extension only when its sources are newer",
    "CUTE_DSL_CACHE_DIR": "its key is not checked; TRTLLM_CUTE_DSL_CACHE_DIR keeps the compiles",
    "TRTLLM_DG_CACHE_DIR": "its key holds only the GEMM shape",
}


class StoreError(Exception):
    """A store, or a part of it, that cannot be used."""


def log(message: str) -> None:
    print(f"[kernel_cache] {message}", file=sys.stderr, flush=True)


def flashinfer_workspace_root(environ: Mapping[str, str]) -> str | None:
    """Directory of the per-rank FlashInfer workspaces in ``$TRTLLM_KERNEL_CACHE_DIR``, if set."""
    root = environ.get(KERNEL_CACHE_DIR_ENV)
    if not root:
        return None
    return str(Path(os.path.expanduser(root)) / _CACHE_BY_ENV["FLASHINFER_WORKSPACE_BASE"].subdir)


def _record_rows(name: str, package_dir: Path | None = None) -> list[tuple[Path, str, str]]:
    """``(installed path, path in RECORD, recorded hash)`` of each file of distribution ``name``.

    Only files with a recorded hash are listed. The list is empty when the distribution is not
    installed, has no RECORD, or does not install ``package_dir``.
    """
    try:
        distribution = importlib.metadata.distribution(name)
        text = distribution.read_text("RECORD")
        if package_dir is not None and os.path.realpath(
            distribution.locate_file(package_dir.name)
        ) != os.path.realpath(package_dir):
            return []
    except (importlib.metadata.PackageNotFoundError, OSError, ValueError):
        return []
    rows = []
    for row in csv.reader((text or "").splitlines()):
        if len(row) >= 2 and row[1].startswith("sha256="):
            rows.append((Path(distribution.locate_file(row[0])), row[0], row[1]))
    return rows


def source_digests(package_dir: Path | None = None) -> dict[str, str]:
    """Digest of the files of each :attr:`Cache.source_tree`, by tree.

    The digest names each file's path and the sha256 that the RECORD of the installed wheel lists
    for it, so no file is read. Bytecode caches are left out, as pip writes them at install time. A
    tree gets no digest when the RECORD lists no file of it, for instance after a source install.

    Args:
        package_dir: The ``tensorrt_llm`` package that the caller uses. The digests are empty when
            the installed distribution does not provide it.
    """
    trees = sorted({cache.source_tree for cache in CACHES if cache.source_tree})
    prefixes = {tree: f"tensorrt_llm/{tree}/" for tree in trees}
    hashes = {tree: hashlib.sha256() for tree in trees}
    counts = dict.fromkeys(trees, 0)
    for _, name, recorded in sorted(_record_rows("tensorrt_llm", package_dir), key=lambda r: r[1]):
        if "/__pycache__/" in name:
            continue
        for tree, prefix in prefixes.items():
            if name.startswith(prefix):
                hashes[tree].update(f"{name[len(prefix) :]}\0{recorded}\n".encode())
                counts[tree] += 1
    return {tree: hashes[tree].hexdigest()[:16] for tree in trees if counts[tree]}


def configure(
    environ: MutableMapping[str, str] | None = None, package_dir: Path | None = None
) -> dict[str, str]:
    """Point the caches of :data:`CACHES` into ``$TRTLLM_KERNEL_CACHE_DIR``.

    A cache whose variable is set keeps it.

    Args:
        environ: The environment to update; ``os.environ`` by default.
        package_dir: The ``tensorrt_llm`` package whose RECORD names the directories of the caches
            with a :attr:`Cache.source_tree`.

    Returns:
        The variables that were set, with their values.
    """
    environ = os.environ if environ is None else environ
    root = environ.get(KERNEL_CACHE_DIR_ENV, "")
    if not root:
        return {}
    root = Path(os.path.expanduser(root))
    digests = None
    changed = {}
    for cache in CACHES:
        if cache.env in environ:
            continue
        path = root / cache.subdir
        if cache.source_tree:
            if digests is None:
                digests = source_digests(package_dir)
            if cache.source_tree not in digests:
                continue
            path = path / digests[cache.source_tree]
        environ[cache.env] = changed[cache.env] = str(path)
    return changed


def cache_dirs(root: Path, digests: Mapping[str, str]) -> dict[str, Path]:
    """Directory of each cache of :data:`CACHES` under ``root``, by variable name.

    A cache whose source tree has no digest in ``digests`` is left out.
    """
    dirs = {}
    for cache in CACHES:
        path = root / cache.subdir
        if cache.source_tree:
            if cache.source_tree not in digests:
                continue
            path = path / digests[cache.source_tree]
        dirs[cache.env] = path
    return dirs


def safe_name(name: str) -> str:
    """``name`` as one path component: characters other than ``[A-Za-z0-9._-]`` become ``_``."""
    name = re.sub(r"[^A-Za-z0-9._-]", "_", name).lstrip("._-")
    if not _SAFE_NAME.fullmatch(name):
        raise ValueError(f"cannot make a directory name of {name!r}")
    return name


def _query_gpu(*fields: str) -> list[str] | None:
    """``fields`` of GPU 0 by ``nvidia-smi --query-gpu``, or None when it cannot tell."""
    try:
        # nvidia-smi is found on PATH: the driver installs it in different directories.
        output = subprocess.run(  # nosec B607
            ["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader", "-i", "0"],
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError) as error:
        log(f"cannot query the GPU: {error}")
        return None
    values = [value.strip() for value in output.split(",")]
    return values if len(values) == len(fields) else None


def _gpu_architecture(capability: str | None = None) -> str | None:
    if capability is None:
        values = _query_gpu("compute_cap")
        capability = values[0] if values else ""
    if not re.fullmatch(r"\d+\.\d+", capability):
        log(f"cannot read the GPU architecture from {capability!r}")
        return None
    return "sm" + capability.replace(".", "")


def _cuda_version() -> str | None:
    version = os.environ.get("CUDA_VERSION", "").strip()
    if not version:
        try:
            with open("/usr/local/cuda/version.json", encoding="utf-8") as f:
                version = str(json.load(f)["cuda"]["version"])
        except (OSError, ValueError, KeyError, TypeError) as error:
            log(f"cannot read the CUDA version: {error}")
            return None
    return version if re.fullmatch(r"[0-9.]+", version) else None


def _distribution_versions() -> dict[str, str]:
    versions = {}
    for name in VERSIONED_DISTRIBUTIONS:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "none"
    return versions


def _check_owned(path: Path, info: os.stat_result | None = None) -> os.stat_result:
    """Raise unless ``path`` is a directory or file of this user that others cannot change."""
    info = info or os.lstat(path)
    if not (stat.S_ISDIR(info.st_mode) or stat.S_ISREG(info.st_mode)):
        raise StoreError(f"{path} is neither a directory nor a regular file")
    if info.st_uid != os.getuid() or info.st_mode & 0o022:
        raise StoreError(f"{path} is not owned by this user or is writable by others")
    return info


def check_store(store: Path) -> None:
    """Raise unless ``store`` is a directory that no other user can write to or replace."""
    info = os.stat(store)
    if not stat.S_ISDIR(info.st_mode):
        raise StoreError(f"{store} is not a directory")
    if info.st_mode & stat.S_IWOTH:
        raise StoreError(f"{store} is writable by all users")
    if info.st_uid not in (0, os.getuid()):
        raise StoreError(f"{store} is owned by another user")


def _relative(name: str) -> PurePosixPath:
    path = PurePosixPath(name)
    if path.is_absolute() or not path.parts or any(p in ("", ".", "..") for p in path.parts):
        raise StoreError(f"bad path {name!r} in a record")
    return path


def _copy_file(src: Path, dst: Path, root: str, entry: list, deadline: float) -> None:
    """Copy an entry's file, checking its size, owner and sha256, with its mtime and mode.

    ``root`` is the real path of the directory of objects, which ``src`` must not leave.
    """
    size, sha256, mtime_ns, mode = entry
    if time.monotonic() > deadline:
        raise TimeoutError("ran out of time")
    if not os.path.realpath(src).startswith(root + os.sep):
        raise StoreError(f"{src} leaves {root}")
    info = _check_owned(src)
    if not stat.S_ISREG(info.st_mode) or info.st_size != size:
        raise StoreError(f"{src} does not match its entry")
    digest = hashlib.sha256()
    with open(src, "rb") as fin, open(dst, "xb") as fout:
        while chunk := fin.read(_CHUNK):
            digest.update(chunk)
            fout.write(chunk)
            if time.monotonic() > deadline:
                raise TimeoutError("ran out of time")
    if digest.hexdigest() != sha256:
        raise StoreError(f"{src} does not match its sha256")
    os.chmod(dst, (int(mode) & 0o755) | 0o600)
    os.utime(dst, ns=(int(mtime_ns), int(mtime_ns)))


def _run_all(pool: concurrent.futures.Executor, calls: list[tuple]) -> list:
    """Run ``calls``, each ``(function, *args)``, on ``pool``.

    On the first error, cancels the calls that have not started and raises the error.

    Returns:
        The results, in the order of ``calls``.
    """
    futures = [pool.submit(*call) for call in calls]
    try:
        for future in concurrent.futures.as_completed(futures):
            future.result()
    except BaseException:
        for future in futures:
            future.cancel()
        raise
    return [future.result() for future in futures]


def _remove_cache_dir(path: Path) -> None:
    """Remove a kernel cache directory that ``load`` made, or an empty one; raise for others."""
    if not os.path.lexists(path):
        return
    if not path.is_symlink() and path.is_dir():
        if (path / MARKER).is_file():
            shutil.rmtree(path)
            return
        if not any(path.iterdir()):
            path.rmdir()
            return
    raise StoreError(f"{path} exists and was not made by load")


def _make_cache_dir(path: Path, info: dict) -> None:
    """Make a kernel cache directory that a later ``load`` may replace.

    Its marker records ``info`` and when it was made, which :func:`usage` takes as the time of the
    load: the files that a load copies keep the older mtimes of their builds.
    """
    path.mkdir(mode=0o755)
    marker = {**info, "loaded_at_ns": time.time_ns()}
    (path / MARKER).write_text(json.dumps(marker), encoding="utf-8")


def _file_hash(path: Path) -> str:
    """The hash of ``path`` as a RECORD writes it."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(_CHUNK):
            digest.update(chunk)
    return "sha256=" + base64.urlsafe_b64encode(digest.digest()).rstrip(b"=").decode()


def _installed_files(name: str) -> list[tuple[Path, str]]:
    """The files that distribution ``name`` installed with a hash in its RECORD, with the hash."""
    return [(path, recorded) for path, _, recorded in _record_rows(name)]


def settle_ninja_sources() -> tuple[int, int]:
    """Give the installed files that the kept ninja builds compile :data:`SOURCE_MTIME`.

    Only files whose contents match their RECORD get it, so ninja still rebuilds from a file that
    was changed after the install. Python files keep their mtime, which their bytecode caches
    record.

    Returns:
        How many files got it, and how many did not match their RECORD.
    """
    settled = changed = 0
    for name in sorted({name for cache in CACHES for name in cache.ninja_sources}):
        failed = []
        for path, recorded in _installed_files(name):
            if path.suffix in (".py", ".pyc") or path.is_symlink() or not path.is_file():
                continue
            try:
                if _file_hash(path) != recorded:
                    changed += 1
                    continue
                os.utime(path, (SOURCE_MTIME, SOURCE_MTIME))
                settled += 1
            except OSError as error:
                failed.append(f"{path}: {error}")
        if failed:
            log(f"kept the mtime of {len(failed)} files of {name}, such as {failed[0]}")
    return settled, changed


def _skipped(relative: PurePosixPath, cache: Cache) -> bool:
    """Whether the store leaves out a path of ``cache``: excluded, a lock or a temporary file."""
    if any(
        relative.parts[: len(PurePosixPath(e).parts)] == PurePosixPath(e).parts
        for e in cache.exclude
    ):
        return True
    name = relative.name
    return (
        name.endswith((".lock", ".tmp", ".partial"))
        or name.startswith(".tmp")
        or any(part.startswith("tmp.pid_") for part in relative.parts)
    )


def _cache_files(path: Path, cache: Cache) -> list[tuple[PurePosixPath, Path]]:
    """The files of ``cache`` in its directory ``path`` that a store keeps, by path in ``path``."""
    files = []
    if not path.is_dir() or path.is_symlink():
        return files
    for parent, dirnames, filenames in os.walk(path):
        dirnames[:] = [d for d in dirnames if not Path(parent, d).is_symlink()]
        for filename in filenames:
            file = Path(parent, filename)
            if file.is_symlink() or not file.is_file():
                continue
            relative = PurePosixPath(file.relative_to(path).as_posix())
            if not _skipped(relative, cache):
                files.append((relative, file))
    return files


def unit_key(cache: Cache, relative: PurePosixPath) -> str:
    """The unit of the file at ``relative`` in the directory of ``cache``.

    A unit is what one build makes and a load copies whole, from the job that added it: the
    directory of a Triton kernel or of a DeepGEMM kernel, a FlashInfer module's build and generated
    sources in one workspace (the build records the workspace's path), or else the file. The key
    of a directory ends with ``/``.
    """
    parts = relative.parts
    if cache.subdir == "triton" and len(parts) > 1:
        return parts[0] + "/"
    if cache.subdir == "inductor" and len(parts) > 3 and parts[0] == "triton":
        return "/".join(parts[:3]) + "/"
    if cache.subdir == "deep_gemm" and len(parts) > 2 and parts[0] == "cache":
        return "/".join(parts[:2]) + "/"
    if cache.subdir == "flashinfer":
        for index, part in enumerate(parts[:-2]):
            if part in ("cached_ops", "generated"):
                return "/".join(parts[:index] + parts[index + 1 : index + 2]) + "/"
    return relative.as_posix()


def collect_units(root: Path, digests: Mapping[str, str]) -> dict[str, dict[str, dict[str, Path]]]:
    """The files of the kernel cache directory ``root`` that the store keeps.

    Returns:
        By variable of the cache, unit and path in the cache's directory.
    """
    units: dict[str, dict[str, dict[str, Path]]] = {}
    for name, path in cache_dirs(root, digests).items():
        cache = _CACHE_BY_ENV[name]
        for relative, file in _cache_files(path, cache):
            if relative.name in cache.node_files:
                continue
            key = unit_key(cache, relative)
            units.setdefault(name, {}).setdefault(key, {})[relative.as_posix()] = file
    return units


def node_versions() -> dict[str, str] | None:
    """What the type keys of this node name, or None when it cannot tell.

    The GPU architecture and driver, the CUDA version, the Python ABI and the versions of
    :data:`VERSIONED_DISTRIBUTIONS`.
    """
    gpu = _query_gpu("compute_cap", "driver_version")
    architecture = _gpu_architecture(gpu[0]) if gpu else None
    cuda = _cuda_version()
    abi = sysconfig.get_config_var("SOABI")
    if architecture is None or cuda is None or not abi or not re.fullmatch(r"[0-9.]+", gpu[1]):
        return None
    return {
        "architecture": architecture,
        "driver": gpu[1],
        "cuda": cuda,
        "abi": abi,
        **_distribution_versions(),
    }


@dataclasses.dataclass(frozen=True)
class UnitType:
    """The units of one cache that the jobs of nodes with the same versions share.

    Attributes:
        cache: The cache.
        path: Directory of the type, ``<store>/layout-2/<architecture>-<ABI>/<subdir>/<digest>``.
        key: What the digest stands for, which :data:`TYPE_KEY` records in ``path``.
    """

    cache: Cache
    path: Path
    key: dict


def unit_types(
    store: Path, versions: Mapping[str, str], digests: Mapping[str, str]
) -> dict[str, UnitType]:
    """The type of each cache's units on a node with ``versions``, by variable.

    A cache whose source tree has no digest in ``digests`` has none.
    """
    root = store / LAYOUT / safe_name(f"{versions['architecture']}-{versions['abi']}")
    types = {}
    for cache in CACHES:
        key = {name: versions[name] for name in cache.pool_key}
        if cache.source_tree:
            if cache.source_tree not in digests:
                continue
            key["source"] = digests[cache.source_tree]
        digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]
        types[cache.env] = UnitType(cache, root / cache.subdir / digest, key)
    return types


def check_pool(store: Path, unit_type: UnitType) -> None:
    """Raise unless the store and the directories of ``unit_type`` are safe to read code from."""
    check_store(store)
    path = unit_type.path
    for directory in (
        store / LAYOUT,
        path.parent.parent,
        path.parent,
        path,
        path / UNITS,
        path / USES,
        path / OBJECTS,
        path / QUARANTINE_DIR,
    ):
        if os.path.lexists(directory):
            _check_owned(directory)


_SHA256 = re.compile(r"[0-9a-f]{64}")


def _valid_entry(entry: object) -> bool:
    """Whether ``entry`` is ``[size, sha256, mtime_ns, mode]``."""
    return (
        isinstance(entry, list)
        and len(entry) == 4
        and all(isinstance(entry[i], int) and entry[i] >= 0 for i in (0, 2, 3))
        and isinstance(entry[1], str)
        and _SHA256.fullmatch(entry[1]) is not None
    )


@dataclasses.dataclass
class Record:
    """The units that the job of one node added to a type, and the units of the type it read."""

    path: Path
    data: dict
    quarantined: bool

    @property
    def name(self) -> str:
        return self.data["name"]

    @property
    def units(self) -> dict[str, dict[str, list]]:
        return self.data["units"]

    @property
    def used(self) -> list[str]:
        return self.data["used"]


def read_record(path: Path, cache: Cache) -> Record | None:
    """The record at ``path``, or None when it is foreign or invalid.

    Each file of a unit must belong to the unit by :func:`unit_key`.
    """
    try:
        if not stat.S_ISREG(_check_owned(path).st_mode):
            raise StoreError(f"{path} is not a file")
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if not (
            isinstance(data, dict)
            and data.get("format") == FORMAT
            and isinstance(data.get("name"), str)
            and _SAFE_NAME.fullmatch(data["name"])
            and isinstance(data.get("published_at"), (int, float))
            and isinstance(data.get("units"), dict)
            and isinstance(data.get("used"), list)
        ):
            raise StoreError(f"{path} is not a record of units")
        for unit, files in data["units"].items():
            if not isinstance(files, dict) or not files:
                raise StoreError(f"unit {unit!r} has no files")
            for name, entry in files.items():
                if unit_key(cache, _relative(name)) != unit or not _valid_entry(entry):
                    raise StoreError(f"{name!r} is not a file of unit {unit!r}")
    except (OSError, ValueError, StoreError) as error:
        log(f"skipping {path}: {error}")
        return None
    quarantined = os.path.lexists(path.parent.parent / QUARANTINE_DIR / path.name)
    return Record(path, data, quarantined)


def list_records(unit_type: UnitType) -> list[Record]:
    """The records of ``unit_type``, oldest first, quarantined ones included."""
    directory = unit_type.path / UNITS
    if not directory.is_dir():
        return []
    records = []
    for path in directory.iterdir():
        if path.name.startswith(".") or path.suffix != ".json":
            continue
        record = read_record(path, unit_type.cache)
        if record is not None:
            records.append(record)
    records.sort(key=lambda r: (r.data["published_at"], r.path.name))
    return records


def pool_units(records: list[Record]) -> dict[str, dict[str, list]]:
    """The files of each unit that a load copies: those of its oldest record not quarantined."""
    units: dict[str, dict[str, list]] = {}
    for record in records:
        if not record.quarantined:
            for unit, files in record.units.items():
                units.setdefault(unit, files)
    return units


def _load_unit(objects: str, base: Path, files: dict[str, list], deadline: float) -> str | None:
    """Copy one unit's files from the directory ``objects`` to ``base``.

    Returns:
        None, or why the unit was not copied; its copied files are then removed.
    """
    copied = []
    try:
        for name, entry in files.items():
            dst = base / _relative(name)
            copied.append(dst)
            _copy_file(Path(objects, entry[1][:2], entry[1]), dst, objects, entry, deadline)
    except (OSError, StoreError, TimeoutError) as error:
        for path in copied:
            path.unlink(missing_ok=True)
        return str(error) or type(error).__name__
    return None


def _remove_empty_dirs(base: Path, files: dict[str, list]) -> None:
    """Remove the directories under ``base`` that only the files of a unit left out of a load fill.

    A library then finds no trace of the unit, as in an empty cache.
    """
    for name in files:
        directory = (base / _relative(name)).parent
        while directory != base and base in directory.parents:
            try:
                directory.rmdir()
            except OSError:
                break
            directory = directory.parent


def load_pool(store: Path, dest: Path, timeout: float, reserve_bytes: int) -> tuple[str, dict]:
    """Copy every unit of the pool's types for this node to ``dest``.

    A unit that cannot be copied whole is left out, as are the units still to copy when the
    timeout passes; the load is cold when it copies none. After a warm load,
    :func:`settle_ninja_sources` lets ninja take the loaded builds as current.

    Returns:
        ``"warm:<name>"``, where ``<name>`` is the newest run that added units of these types, or
        ``"cold"``, and a summary of the load. ``dest`` then holds the loaded units, or no caches
        when cold. A ``dest`` that ``load`` did not make and that is not empty is left alone, and
        the load is cold.
    """
    start = time.monotonic()
    deadline = start + timeout
    summary = {"units": 0, "files": 0, "bytes": 0}
    try:
        _remove_cache_dir(dest)
    except (OSError, StoreError) as error:
        log(f"using no caches: {error}")
        return "cold", summary
    partial = dest.with_name(f"{dest.name}.partial-{os.getpid()}")
    try:
        versions = node_versions()
        if versions is None:
            raise StoreError("cannot tell which units this node can use")
        digests = source_digests()
        dirs = cache_dirs(partial, digests)
        # Per unit: the type's objects directory, the cache directory and the unit's files.
        plan: list[tuple[str, Path, dict[str, list]]] = []
        records = 0
        adders = []
        for name, unit_type in unit_types(store, versions, digests).items():
            check_pool(store, unit_type)
            found = list_records(unit_type)
            records += len(found)
            adders += [record for record in found if record.units and not record.quarantined]
            objects = os.path.realpath(unit_type.path / OBJECTS)
            plan += [(objects, dirs[name], files) for files in pool_units(found).values()]
        if not plan:
            raise StoreError("the pool has no units for this node")
        newest = max(adders, key=lambda record: (record.data["published_at"], record.path.name))
        total = sum(entry[0] for _, _, files in plan for entry in files.values())
        free = shutil.disk_usage(dest.parent).free
        if free < total + reserve_bytes:
            raise StoreError(f"{free} bytes free for units of {total} bytes")
        _make_cache_dir(partial, {"store": str(store)})
        for _, base, files in plan:
            for name in files:
                (base / _relative(name)).parent.mkdir(parents=True, exist_ok=True)
        with concurrent.futures.ThreadPoolExecutor(_COPY_WORKERS) as pool:
            errors = list(pool.map(lambda item: _load_unit(*item, deadline), plan))
        for (_, base, files), error in zip(plan, errors):
            if error is not None:
                _remove_empty_dirs(base, files)
        loaded = [files for (_, _, files), error in zip(plan, errors) if error is None]
        failed = [error for error in errors if error is not None]
        if not loaded:
            raise StoreError(
                f"copied none of {len(plan)} units, the first failing because {failed[0]}"
            )
        os.rename(partial, dest)
        if failed:
            log(f"left out {len(failed)} of {len(plan)} units, the first because {failed[0]}")
        summary.update(
            units=len(loaded),
            files=sum(len(files) for files in loaded),
            bytes=sum(entry[0] for files in loaded for entry in files.values()),
            records=records,
            failed_units=len(failed),
        )
        state = f"warm:{newest.name}"
    except (OSError, ValueError, StoreError, TimeoutError) as error:
        log(f"starting cold: {error}")
        shutil.rmtree(partial, ignore_errors=True)
        _make_cache_dir(dest, {"store": str(store)})
        state = "cold"
    if state != "cold":
        summary["settled_sources"], summary["changed_sources"] = settle_ninja_sources()
    summary["seconds"] = round(time.monotonic() - start, 1)
    return state, summary


def _loaded_at(source: Path) -> int | None:
    """When ``load`` made the kernel cache directory ``source``, from its marker."""
    try:
        marker = json.loads((source / MARKER).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    value = marker.get("loaded_at_ns") if isinstance(marker, dict) else None
    return value if isinstance(value, int) else None


def _file_usage(path: Path, loaded_at: int | None) -> tuple[os.stat_result, bool, bool] | None:
    """The status of a file of a kernel cache directory, whether load copied it, and whether read.

    A load gives a file the mtime of its build, as atime too, and the first read after the load
    moves the atime on; a file that the job wrote is newer than the load.
    """
    try:
        info = os.stat(path)
    except OSError:
        return None
    loaded = loaded_at is not None and info.st_mtime_ns < loaded_at
    return info, loaded, loaded and info.st_atime_ns > info.st_mtime_ns


def _read_file(src: Path, deadline: float, out: BinaryIO | None = None) -> tuple[str, int]:
    """Read ``src``, writing it to ``out`` if given.

    Returns:
        The sha256 and the size of what was read.
    """
    digest = hashlib.sha256()
    size = 0
    with open(src, "rb") as fin:
        while chunk := fin.read(_CHUNK):
            digest.update(chunk)
            if out is not None:
                out.write(chunk)
            size += len(chunk)
            if time.monotonic() > deadline:
                raise TimeoutError("ran out of time")
    return digest.hexdigest(), size


def _store_object(src: Path, objects: Path, deadline: float) -> tuple[list, bool]:
    """Copy ``src`` into ``objects`` under its sha256, unless an object has its contents.

    ``src`` is hashed before anything is written, so a file that the pool has costs no write. The
    copy is written next to the object, which spreads the files that the jobs storing at the same
    time create over the subdirectories of ``objects``. An object, once in place, is never
    replaced: of the jobs that store the same contents at the same time, the first to link its
    copy wins and the others drop theirs. On a shared file system, replacing a file while another
    client touches it fails that client's call.

    Returns:
        The file's entry in a record, ``[size, sha256, mtime_ns, mode]``, and whether the object
        was in place.
    """
    info = os.stat(src)
    sha256, size = _read_file(src, deadline)
    entry = [size, sha256, info.st_mtime_ns, stat.S_IMODE(info.st_mode)]
    final = objects / sha256[:2] / sha256
    try:
        # A newer mtime keeps prune_pool from removing the object before the record names it.
        os.utime(final)
        return entry, True
    except FileNotFoundError:
        pass
    final.parent.mkdir(mode=0o755, exist_ok=True)
    incoming = final.with_name(
        f".incoming-{socket.gethostname()}-{os.getpid()}-{threading.get_ident()}"
    )
    try:
        with open(incoming, "wb") as fout:
            copied = _read_file(src, deadline, fout)
        if copied != (sha256, size):
            raise StoreError(f"{src} changed while it was stored")
        os.chmod(incoming, 0o444)
        try:
            os.link(incoming, final)
        except FileExistsError:
            # Another job stored the same contents first.
            pass
    finally:
        incoming.unlink(missing_ok=True)
    return entry, False


def _temporary(final: Path) -> Path:
    """A path next to ``final`` that no other thread, process or host writes."""
    host = socket.gethostname()
    return final.with_name(f".{final.name}.{host}.{os.getpid()}.{threading.get_ident()}")


def _write_new(final: Path, data: dict) -> bool:
    """Write ``data`` as the read-only file ``final``, unless it exists.

    Of the jobs that write ``final`` at the same time, the first to link its file wins.
    """
    incoming = _temporary(final)
    try:
        incoming.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
        os.chmod(incoming, 0o444)
        os.link(incoming, final)
    except FileExistsError:
        return False
    finally:
        incoming.unlink(missing_ok=True)
    return True


def _replace(final: Path, data: dict) -> None:
    """Replace the file ``final`` with the read-only ``data`` at once, for readers too."""
    incoming = _temporary(final)
    try:
        incoming.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
        os.chmod(incoming, 0o444)
        os.replace(incoming, final)
    finally:
        incoming.unlink(missing_ok=True)


def _add_units(
    unit_type: UnitType,
    publisher: str,
    info: dict,
    new: dict[str, dict[str, Path]],
    used: list[str],
    deadline: float,
) -> bool:
    """Store the files of the units ``new`` with a record of them, and a list of the units ``used``.

    Loads read the records only, so a job that adds no units costs later loads nothing.
    """
    path = unit_type.path
    record = path / UNITS / f"{publisher}.json"
    uses = path / USES / f"{publisher}.json"
    for written in (record, uses):
        if os.path.lexists(written):
            log(f"not storing: {written} exists")
            return False
    for directory in (path / OBJECTS, path / UNITS, path / USES):
        directory.mkdir(mode=0o755, parents=True, exist_ok=True)
    if not (path / TYPE_KEY).exists():
        # Every job of the type writes the same key.
        _write_new(path / TYPE_KEY, {"cache": unit_type.cache.subdir, **unit_type.key})
    header = {**info, "type": unit_type.key}
    if new:
        calls = [
            (_store_object, file, path / OBJECTS, deadline)
            for files in new.values()
            for file in files.values()
        ]
        with concurrent.futures.ThreadPoolExecutor(_COPY_WORKERS) as pool:
            stored = _run_all(pool, calls)
        entries = iter(entry for entry, _ in stored)
        units = {unit: {name: next(entries) for name in files} for unit, files in new.items()}
        data = {**header, "published_at": time.time(), "units": units, "used": []}
        if not _write_new(record, data):
            log(f"not storing: another job stored {record} first")
            return False
        # A prune may have removed an object that was in place between this job's finding it and
        # naming it: the record now keeps the object from later prunes, so it is put back.
        for (_, file, objects, _), (entry, in_place) in zip(calls, stored):
            if in_place and not (objects / entry[1][:2] / entry[1]).exists():
                _store_object(file, objects, deadline)
    if used and not _write_new(uses, {**header, "published_at": time.time(), "used": used}):
        log(f"not storing: another job stored {uses} first")
        return False
    return True


def publish_units(
    store: Path,
    scope: str,
    node: int,
    name: str,
    source: Path,
    commit: str,
    max_bytes: int,
    timeout: float,
) -> bool:
    """Add the units of the kernel cache directory ``source`` that the pool lacks.

    The units of each type go into a record of their own, named after the run ``name``, ``scope``
    and ``node``, and the units of the pool that the job read into a list of that name. A unit that
    the load copied and that a prune removed from the pool since is added again only if the job
    read it, and a unit that a quarantine removed since is not added again. A job that would add
    more than ``max_bytes`` bytes adds nothing. Nothing of the pool is removed or replaced;
    :func:`prune_store` removes what no job added or read lately.

    Returns:
        Whether a record or list was written for each type that has new or read units.
    """
    start = time.monotonic()
    deadline = start + timeout
    versions = node_versions()
    if versions is None:
        log("not storing: cannot tell which units this node can use")
        return False
    name = safe_name(name)
    digests = source_digests()
    types = unit_types(store, versions, digests)
    loaded_at = _loaded_at(source)
    publisher = safe_name("-".join(part for part in (name, scope, f"node{node}") if part))
    plans = []
    new_bytes = 0
    for variable, units in collect_units(source, digests).items():
        unit_type = types[variable]
        check_pool(store, unit_type)
        records = list_records(unit_type)
        present = pool_units(records)
        quarantined = {unit for record in records if record.quarantined for unit in record.units}
        new = {}
        used = set()
        gone = 0
        for unit, files in units.items():
            usage = [_file_usage(path, loaded_at) for path in files.values()]
            read = any(u is not None and u[2] for u in usage)
            if unit in present:
                if read:
                    used.add(unit)
                continue
            if all(u is not None and u[1] for u in usage) and (not read or unit in quarantined):
                # The load copied the unit, and a prune or a quarantine removed it since.
                gone += 1
                continue
            new[unit] = files
            new_bytes += sum(u[0].st_size for u in usage if u is not None)
        plans.append((unit_type, new, sorted(used)))
        log(
            f"{unit_type.cache.subdir}: {len(new)} new units of {len(units)}, "
            f"{len(used)} of the pool's {len(present)} read, {gone} loaded ones left the pool"
        )
    if new_bytes > max_bytes:
        log(f"not storing {new_bytes} new bytes, more than {max_bytes}")
        return False
    info = {
        "format": FORMAT,
        "name": name,
        "scope": scope,
        "node": node,
        "commit": commit,
        "host": socket.gethostname(),
    }
    stored = True
    for unit_type, new, used in plans:
        if not new and not used:
            continue
        # On a shared file system, a store can fail while a prune removes files of the type. A type
        # that fails is tried once more, and does not stop the other types.
        for last in (False, True):
            try:
                check_pool(store, unit_type)
                stored &= _add_units(unit_type, publisher, info, new, used, deadline)
                break
            except (OSError, StoreError) as error:
                frame = traceback.extract_tb(error.__traceback__)[-1]
                log(
                    f"not storing {unit_type.cache.subdir} ({frame.name}, line {frame.lineno}): "
                    f"{error}"
                )
                if last or isinstance(error, (StoreError, TimeoutError)):
                    stored = False
                    break
    elapsed = time.monotonic() - start
    if stored:
        log(f"stored {new_bytes} new bytes as {publisher}, {elapsed:.1f} s")
    else:
        log(f"stored some types of units only, as {publisher}, {elapsed:.1f} s")
    return stored


def _read_uses(path: Path) -> tuple[float, list[str]] | None:
    """When the job of the list of read units at ``path`` stored it, and the units; None if invalid."""
    try:
        if not stat.S_ISREG(_check_owned(path).st_mode):
            raise StoreError(f"{path} is not a file")
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if not (
            isinstance(data, dict)
            and data.get("format") == FORMAT
            and isinstance(data.get("published_at"), (int, float))
            and isinstance(data.get("used"), list)
            and all(isinstance(unit, str) for unit in data["used"])
        ):
            raise StoreError(f"{path} is not a list of units")
    except (OSError, ValueError, StoreError) as error:
        log(f"skipping {path}: {error}")
        return None
    return data["published_at"], data["used"]


def _read_index(unit_type: UnitType) -> dict[str, float] | None:
    """When a job last added or read each unit of ``unit_type``, or None without a valid index."""
    path = unit_type.path / INDEX
    try:
        if not stat.S_ISREG(_check_owned(path).st_mode):
            raise StoreError(f"{path} is not a file")
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        last_used = data.get("last_used") if isinstance(data, dict) else None
        if not (
            isinstance(last_used, dict)
            and data.get("format") == FORMAT
            and all(isinstance(at, (int, float)) for at in last_used.values())
        ):
            raise StoreError(f"{path} is not an index of units")
    except FileNotFoundError:
        return None
    except (OSError, ValueError, StoreError) as error:
        log(f"ignoring {path}: {error}")
        return None
    return last_used


def prune_pool(unit_type: UnitType, keep_days: float) -> None:
    """Remove the units that no job added or read in the last ``keep_days`` days, and leftovers.

    The lists of read units go into the type's index of when a job last added or read each unit
    (:data:`INDEX`), which loads do not read. Without a valid index, every unit of the pool counts
    as read now. A record keeps the units that remain and goes with the last of them. An object
    goes when no record named it for a day (:data:`GRACE_SECONDS`), and an unfinished file when it
    is a day old.
    """
    now = time.time()
    horizon = now - keep_days * 24 * 3600
    records = list_records(unit_type)
    objects = unit_type.path / OBJECTS
    uses = []
    for path in _entries(unit_type.path / USES):
        if not path.name.startswith(".") and path.suffix == ".json":
            found = _read_uses(path)
            if found is not None:
                uses.append((path, found))
    last_used = _read_index(unit_type)
    if last_used is None:
        last_used = {unit: now for record in records for unit in (*record.units, *record.used)}

    def mark(units, at: float) -> None:
        for unit in units:
            last_used[unit] = max(at, last_used.get(unit, at))

    for record in records:
        mark((*record.units, *record.used), record.data["published_at"])
    for _, (at, used) in uses:
        mark(used, at)
    live = {unit for unit, at in last_used.items() if at >= horizon}
    recent = {record.path for record in records if record.data["published_at"] >= horizon}
    # The records that lose units, each with the units that it keeps.
    changes = []
    dropped = set()
    referenced = set()
    remaining = set()
    for record in records:
        units = record.units
        if record.path not in recent:
            kept = {unit: files for unit, files in units.items() if unit in live}
            if not kept or len(kept) < len(units):
                changes.append((record, kept))
                dropped.update(
                    entry[1]
                    for unit, files in units.items()
                    if unit not in kept
                    for entry in files.values()
                )
                units = kept
        referenced.update(entry[1] for files in units.values() for entry in files.values())
        remaining.update(units)
    # A new mtime starts the grace of the objects that no record will name, before the records
    # change: a load that read a record before then can still copy the record's objects.
    for sha256 in dropped - referenced:
        try:
            os.utime(objects / sha256[:2] / sha256)
        except OSError:
            pass
    removed_records = 0
    for record, kept in changes:
        try:
            if kept:
                _replace(record.path, {**record.data, "units": kept, "used": []})
            else:
                record.path.unlink()
                removed_records += 1
        except OSError as error:
            log(f"cannot prune {record.path}: {error}")
            referenced.update(
                entry[1] for files in record.units.values() for entry in files.values()
            )
            remaining.update(record.units)
    index = {unit: at for unit, at in sorted(last_used.items()) if at >= horizon}
    try:
        _replace(unit_type.path / INDEX, {"format": FORMAT, "pruned_at": now, "last_used": index})
    except OSError as error:
        log(f"cannot write {unit_type.path / INDEX}: {error}")
    else:
        for path, _ in uses:
            path.unlink(missing_ok=True)
    cutoff = now - GRACE_SECONDS

    def remove_if_old(path: Path) -> int | None:
        """Remove ``path`` if it did not change within the grace; returns its size if removed."""
        try:
            info = os.lstat(path)
            if info.st_mtime < cutoff:
                path.unlink()
                return info.st_size
        except OSError:
            pass
        return None

    removed = []
    if objects.is_dir():
        for path in objects.iterdir():
            if path.name.startswith("."):
                remove_if_old(path)
            elif path.is_dir() and not path.is_symlink():
                for obj in path.iterdir():
                    if obj.name not in referenced and (size := remove_if_old(obj)) is not None:
                        removed.append(size)
    # Unfinished files, and the turns of earlier prunes (_prune_turn).
    for directory in (unit_type.path, unit_type.path / UNITS, unit_type.path / USES):
        for path in _entries(directory):
            if path.name.startswith("."):
                remove_if_old(path)
    for path in _entries(unit_type.path / QUARANTINE_DIR):
        if path.name.startswith("."):
            remove_if_old(path)
        elif not os.path.lexists(unit_type.path / UNITS / path.name):
            path.unlink(missing_ok=True)
    total = len({unit for record in records for unit in record.units})
    log(
        f"pruned {'/'.join(unit_type.path.parts[-3:])}: {len(remaining)} of {total} units kept, "
        f"{removed_records} records and {len(removed)} objects of {sum(removed)} bytes removed"
    )


def _entries(directory: Path) -> list[Path]:
    return list(directory.iterdir()) if directory.is_dir() else []


def store_unit_types(store: Path) -> list[UnitType]:
    """Every type of units in ``store``, whichever nodes it is for."""
    caches = {cache.subdir: cache for cache in CACHES}
    types = []
    for root in _entries(store / LAYOUT):
        for directory in _entries(root):
            cache = caches.get(directory.name)
            for path in _entries(directory) if cache else ():
                try:
                    _check_owned(path / TYPE_KEY)
                    key = json.loads((path / TYPE_KEY).read_text(encoding="utf-8"))
                except (OSError, ValueError, StoreError):
                    continue
                if isinstance(key, dict) and key.pop("cache", None) == cache.subdir:
                    types.append(UnitType(cache, path, key))
    return types


def _prune_turn(unit_type: UnitType, interval: float) -> bool:
    """Whether this job prunes ``unit_type`` now.

    Time is cut into intervals of ``interval`` seconds. In each, the first job to take the turn
    prunes, unless a job took the turn of the interval before. Prunes of a type thus start at least
    ``interval`` seconds apart, and one ends before the next starts unless it takes that long.
    """
    turn = int(time.time() // interval)
    if os.path.lexists(unit_type.path / f".prune-{turn - 1}"):
        return False
    try:
        fd = os.open(unit_type.path / f".prune-{turn}", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
    except (FileExistsError, PermissionError):
        # Another job took the turn. An NFS server can refuse the exclusive create of an existing
        # read-only file with EACCES.
        return False
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(json.dumps({"host": socket.gethostname(), "pid": os.getpid()}))
    return True


def prune_store(
    store: Path,
    keep_days: float,
    interval: float | None = None,
    deadline: float = float("inf"),
) -> int:
    """Prune each type of units in ``store`` whose turn this job takes (:func:`prune_pool`).

    Of the jobs that prune at the same time, one prunes a type, at most once every ``interval``
    seconds (:data:`PRUNE_INTERVAL` by default; :func:`_prune_turn`). Every type is pruned, so the
    units of versions that no node has any more go too. No type is pruned after ``deadline``
    (:func:`time.monotonic`).

    Returns:
        How many types were pruned.
    """
    check_store(store)
    interval = PRUNE_INTERVAL if interval is None else interval
    pruned = 0
    for unit_type in store_unit_types(store):
        if time.monotonic() > deadline:
            log("not pruning the other types: ran out of time")
            break
        try:
            check_pool(store, unit_type)
            if _prune_turn(unit_type, interval):
                prune_pool(unit_type, keep_days)
                pruned += 1
        except (OSError, StoreError) as error:
            log(f"not pruning {unit_type.path}: {error}")
    if pruned:
        log(f"pruned {pruned} types of units")
    return pruned


def quarantine_units(store: Path, name: str, reason: str) -> int:
    """Keep later loads from using the units that the jobs of run ``name`` added to these types.

    Returns:
        How many records were quarantined.
    """
    versions = node_versions()
    if versions is None:
        raise StoreError("cannot tell which units this node uses")
    mark = json.dumps({"reason": reason, "at": time.time(), "host": socket.gethostname()})
    count = 0
    for unit_type in unit_types(store, versions, source_digests()).values():
        check_pool(store, unit_type)
        for record in list_records(unit_type):
            if record.name != name or record.quarantined:
                continue
            directory = unit_type.path / QUARANTINE_DIR
            directory.mkdir(mode=0o755, exist_ok=True)
            (directory / record.path.name).write_text(mark, encoding="utf-8")
            log(f"quarantined {record.path}: {reason}")
            count += 1
    return count


def _atime_moves(directory: Path) -> bool | None:
    """Whether reading a file in ``directory`` moves its atime on after the file got an old one."""
    probe = directory / f".atime-probe-{os.getpid()}"
    old = SOURCE_MTIME * 10**9
    try:
        probe.write_bytes(b"probe")
        os.utime(probe, ns=(old, old))
        probe.read_bytes()
        return os.stat(probe).st_atime_ns > old
    except OSError:
        return None
    finally:
        probe.unlink(missing_ok=True)


def usage(source: Path) -> dict:
    """What the processes of a job did with the kernel cache directory ``source`` that load made.

    Returns:
        Per cache: the units, files and bytes that ``load`` copied, those of them that a process
        read since, and the ones that the job wrote. Reads are told by atime (:func:`_file_usage`),
        which only some mounts move on (``atime`` in the result).
    """
    loaded_at = _loaded_at(source)
    caches = {}
    for variable, units in collect_units(source, source_digests()).items():
        row = dict.fromkeys(
            (
                f"{kind}_{what}"
                for kind in ("loaded", "used", "new")
                for what in ("units", "files", "bytes")
            ),
            0,
        )
        for files in units.values():
            kinds = set()
            for path in files.values():
                found = _file_usage(path, loaded_at)
                if found is None:
                    continue
                info, loaded, used = found
                for kind, yes in (("loaded", loaded), ("used", used), ("new", not loaded)):
                    if yes:
                        kinds.add(kind)
                        row[f"{kind}_files"] += 1
                        row[f"{kind}_bytes"] += info.st_size
            for kind in kinds:
                row[f"{kind}_units"] += 1
        caches[_CACHE_BY_ENV[variable].subdir] = row
    return {"loaded_at_ns": loaded_at, "atime": _atime_moves(source), "caches": caches}


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    def store_arg(sub: argparse.ArgumentParser) -> None:
        sub.add_argument("--store", type=Path, required=True, help="Directory of the store.")

    def directory_arg(sub: argparse.ArgumentParser) -> None:
        sub.add_argument(
            "--dir",
            type=Path,
            default=os.environ.get(KERNEL_CACHE_DIR_ENV) or None,
            help=f"Kernel cache directory; ${KERNEL_CACHE_DIR_ENV} by default.",
        )

    def keep_days_arg(sub: argparse.ArgumentParser) -> None:
        sub.add_argument(
            "--keep-days",
            type=float,
            default=DEFAULT_KEEP_DAYS,
            help="Keep the units that jobs added or read within this many days.",
        )

    sub = commands.add_parser(
        "load", help="Copy the pool's units for this node into the directory."
    )
    store_arg(sub)
    directory_arg(sub)
    sub.add_argument(
        "--timeout",
        type=float,
        default=600.0,
        help="Seconds before leaving out the units still to copy.",
    )
    sub.add_argument(
        "--reserve-bytes", type=int, default=4 << 30, help="Free bytes to leave on the disk."
    )
    sub.add_argument("--summary", type=Path, help="Write a JSON summary of the load here.")

    sub = commands.add_parser("store", help="Add the directory's units that the pool lacks.")
    store_arg(sub)
    directory_arg(sub)
    sub.add_argument(
        "--name",
        required=True,
        help="The run that the job is part of, starting with its build; a load prints it.",
    )
    sub.add_argument("--scope", default="", help="What the job ran, such as a CI stage.")
    sub.add_argument("--node-index", type=int, default=0, help="Index of this node in the job.")
    sub.add_argument("--commit", default="", help="Commit that the run tested.")
    sub.add_argument(
        "--max-bytes",
        type=int,
        default=DEFAULT_MAX_BYTES,
        help="Add nothing when the new units hold more bytes.",
    )
    sub.add_argument("--timeout", type=float, default=1200.0)

    sub = commands.add_parser(
        "quarantine", help="Keep later loads from using the units that the jobs of a run added."
    )
    store_arg(sub)
    sub.add_argument("--name", required=True, help="The run, as store was given it.")
    sub.add_argument("--reason", default="", help="Why, for the record.")

    sub = commands.add_parser(
        "prune",
        help="Remove the units that no job added or read lately, at most once an hour; "
        "store removes none.",
    )
    store_arg(sub)
    keep_days_arg(sub)
    sub.add_argument(
        "--timeout",
        type=float,
        default=300.0,
        help="Seconds after which no other type of units is pruned.",
    )

    sub = commands.add_parser(
        "usage", help="Report which loaded files the processes read since, and which they added."
    )
    directory_arg(sub)
    sub.add_argument("--summary", type=Path, help="Write the JSON report here.")
    args = parser.parse_args(argv)
    if not getattr(args, "keep_days", 1.0) > 0:
        parser.error("--keep-days must be positive")
    if getattr(args, "node_index", 0) < 0:
        parser.error("--node-index must not be negative")
    if args.command in ("load", "store", "usage") and args.dir is None:
        parser.error(f"--dir is required when {KERNEL_CACHE_DIR_ENV} is not set")
    return args


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    # Directories and files that others can write to are refused when read back.
    os.umask(0o022)
    if args.command == "usage":
        report = usage(args.dir)
        for cache, row in report["caches"].items():
            log(f"usage of {cache}: {row}")
        log(f"atime moves on reads: {report['atime']}")
        if args.summary:
            args.summary.write_text(json.dumps(report), encoding="utf-8")
        return 0
    if args.command == "load":
        state, summary = load_pool(args.store, args.dir, args.timeout, args.reserve_bytes)
        log(f"load: {state}, {summary}")
        if args.summary:
            args.summary.write_text(json.dumps({"state": state, **summary}), encoding="utf-8")
        print(state)
        return 0
    if args.command == "store":
        try:
            stored = publish_units(
                args.store,
                args.scope,
                args.node_index,
                args.name,
                args.dir,
                args.commit,
                args.max_bytes,
                args.timeout,
            )
        except (OSError, ValueError, StoreError) as error:
            log(f"not storing: {error}")
            stored = False
        return 0 if stored else 1
    if args.command == "prune":
        try:
            prune_store(args.store, args.keep_days, deadline=time.monotonic() + args.timeout)
        except (OSError, StoreError) as error:
            log(f"not pruning: {error}")
            return 1
        return 0
    try:
        count = quarantine_units(args.store, args.name, args.reason)
    except (OSError, ValueError, StoreError) as error:
        log(f"not quarantining: {error}")
        return 1
    log(f"quarantined {count} records of {args.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
