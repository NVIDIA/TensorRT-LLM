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
"""Reusable JIT kernel cache (``TRTLLM_KERNEL_CACHE_DIR``) and a store of its snapshots.

With ``TRTLLM_KERNEL_CACHE_DIR=<dir>``, each TensorRT-LLM process keeps the JIT kernels it builds
in ``<dir>`` and reuses the ones that earlier processes built there. :func:`configure`, which
``import tensorrt_llm`` runs before it imports ``torch``, points the caches of :data:`CACHES` into
``<dir>``, except those whose variables are already set. Each of these caches keys a kernel by what
the kernel was built from, or keeps it under a directory named after the rest
(:attr:`Cache.source_tree`). Another TensorRT-LLM version can therefore reuse ``<dir>`` at the same
path (some caches record absolute paths), given the same GPU architecture, CUDA version, Python ABI
and JIT library versions.

Run as a script, the module keeps such a directory between jobs as snapshots in a store,
``<store>/v1/<scope>/node-<index>/<version key>/<name>/``:

* ``load`` replaces the directory with a copy of the newest snapshot of the scope and node index
  that is complete and not quarantined, or of node index 0 when that index has none, and prints
  ``warm:<name>``. Without one, it leaves the directory empty and prints ``cold``. Either way, the
  directory is then one that ``load`` may replace again.
* ``store`` stores the directory as a new snapshot of the scope and node index, then keeps the
  newest ``--keep`` snapshots of them.
* ``quarantine`` keeps later loads from using the snapshots of a scope.

The version key names the GPU architecture, the CUDA version, the Python ABI and the versions of
the JIT libraries, so an upgrade starts new series of snapshots. Run the script as
``python3 -I <path of this file>``; ``python3 -m tensorrt_llm.kernel_cache`` also works but imports
TensorRT-LLM first. The module uses only the standard library.
"""

import argparse
import base64
import concurrent.futures
import csv
import dataclasses
import errno
import hashlib
import importlib.metadata
import json
import os
import re
import shutil
import socket
import stat
import subprocess
import sys
import sysconfig
import time
from collections.abc import Mapping, MutableMapping
from pathlib import Path, PurePosixPath

#: Names the directory of the kernel cache.
KERNEL_CACHE_DIR_ENV = "TRTLLM_KERNEL_CACHE_DIR"
DEFAULT_KEEP = 20
DEFAULT_MAX_BYTES = 16 << 30
LAYOUT_VERSION = "v1"
FORMAT = 1
COMPLETE = "COMPLETE.json"
QUARANTINED = "QUARANTINED"
TREE = "tree"
#: Marks a kernel cache directory that ``load`` made, which a later ``load`` may replace.
MARKER = ".trtllm_kernel_cache.json"
#: Python distributions whose versions are part of the version key.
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
_COPY_WORKERS = 8
_CHUNK = 1 << 20


@dataclasses.dataclass(frozen=True)
class Cache:
    """A JIT cache that the kernel cache directory holds.

    Attributes:
        env: Environment variable that names the cache's directory.
        subdir: Directory of the cache in the kernel cache directory.
        source_tree: Directory of the ``tensorrt_llm`` package whose files the cache's key does not
            fully cover. The cache then lives under a directory named after a digest of those files
            (:func:`source_digests`), and a snapshot keeps only that directory.
        exclude: Paths under ``subdir`` that a snapshot does not keep.
        ninja_sources: Distributions whose installed files the cache's ninja builds compile. pip
            gives the files it installs the install time as mtime, which makes ninja rebuild every
            loaded output, so a warm load gives their files :data:`SOURCE_MTIME`. Each one is in
            :data:`VERSIONED_DISTRIBUTIONS`, so a loaded build was compiled from the same files.
    """

    env: str
    subdir: str
    source_tree: str | None = None
    exclude: tuple[str, ...] = ()
    ninja_sources: tuple[str, ...] = ()


#: The caches of the kernel cache directory. Each one's key covers what the cached code was built
#: from, except where ``source_tree`` adds the rest.
CACHES = (
    # Key: traced MLIR, DSL build, compile options and arch. Its kernels/ directory keys a module's
    # kernels by the sources of that module's directory only, so it is left out.
    Cache("TRTLLM_CUTE_DSL_CACHE_DIR", "trtllm_cute_dsl", exclude=("kernels",)),
    # Key: kernel source and the sources it calls, Triton build, options and target.
    Cache("TRITON_CACHE_DIR", "triton"),
    # Keys: graph or generated source, torch version and configuration.
    Cache("TORCHINDUCTOR_CACHE_DIR", "inductor"),
    # Ninja builds of the sources of FlashInfer and TVM FFI, whose versions are in the version key;
    # CuTe DSL kernels keyed by their sources; downloaded cubins checked by sha256. The ranks of
    # trtllm-llmapi-launch and the workers of an MPI pool each lock a workspace of their own,
    # rank-<n>, in this directory, as they do in the one of TRTLLM_CACHE_DIR.
    Cache(
        "FLASHINFER_WORKSPACE_BASE",
        "flashinfer",
        ninja_sources=("flashinfer-python", "apache-tvm-ffi"),
    ),
    # The CUDA driver's PTX cache, keyed by PTX, driver and GPU.
    Cache("CUDA_CACHE_PATH", "cuda"),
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
        "of a job may load different snapshots"
    ),
    "TORCH_EXTENSIONS_DIR": "ninja rebuilds an extension only when its sources are newer",
    "CUTE_DSL_CACHE_DIR": "its key is not checked; TRTLLM_CUTE_DSL_CACHE_DIR keeps the compiles",
    "TRTLLM_DG_CACHE_DIR": "its key holds only the GEMM shape",
}


class SnapshotError(Exception):
    """A snapshot or store that cannot be used."""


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


def _gpu_architecture() -> str | None:
    try:
        output = subprocess.run(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader", "-i", "0"],
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError) as error:
        log(f"cannot read the GPU architecture: {error}")
        return None
    if not re.fullmatch(r"\d+\.\d+", output):
        log(f"cannot read the GPU architecture from {output!r}")
        return None
    return "sm" + output.replace(".", "")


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


def version_key() -> str | None:
    """Name of the series of snapshots that this node can use, or None when it cannot tell."""
    architecture = _gpu_architecture()
    cuda = _cuda_version()
    abi = sysconfig.get_config_var("SOABI")
    if architecture is None or cuda is None or not abi:
        return None
    parts = {
        "architecture": architecture,
        "cuda": cuda,
        "abi": abi,
        "distributions": _distribution_versions(),
    }
    digest = hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:12]
    return safe_name(f"{architecture}-cuda{cuda}-{abi}-{digest}")


def _check_owned(path: Path, info: os.stat_result | None = None) -> os.stat_result:
    """Raise unless ``path`` is a directory or file of this user that others cannot change."""
    info = info or os.lstat(path)
    if not (stat.S_ISDIR(info.st_mode) or stat.S_ISREG(info.st_mode)):
        raise SnapshotError(f"{path} is neither a directory nor a regular file")
    if info.st_uid != os.getuid() or info.st_mode & 0o022:
        raise SnapshotError(f"{path} is not owned by this user or is writable by others")
    return info


def check_store(store: Path) -> None:
    """Raise unless ``store`` is a directory that no other user can write to or replace."""
    info = os.stat(store)
    if not stat.S_ISDIR(info.st_mode):
        raise SnapshotError(f"{store} is not a directory")
    if info.st_mode & stat.S_IWOTH:
        raise SnapshotError(f"{store} is writable by all users")
    if info.st_uid not in (0, os.getuid()):
        raise SnapshotError(f"{store} is owned by another user")


def scope_root(store: Path, scope: str) -> Path:
    return store / LAYOUT_VERSION / safe_name(scope)


def series_dir(store: Path, scope: str, node: int) -> Path:
    """Directory of the snapshots of ``scope`` that node index ``node`` stored, by version key."""
    return scope_root(store, scope) / f"node-{node}"


def check_series(store: Path, key_dir: Path) -> None:
    """Raise unless the store and its directories down to ``key_dir`` are safe to read code from.

    ``key_dir`` is a version key's directory in a series, ``<series>/<version key>``.
    """
    check_store(store)
    for directory in (store / LAYOUT_VERSION, key_dir.parent.parent, key_dir.parent, key_dir):
        if os.path.lexists(directory):
            _check_owned(directory)


def _relative(name: str) -> PurePosixPath:
    path = PurePosixPath(name)
    if path.is_absolute() or not path.parts or any(p in ("", ".", "..") for p in path.parts):
        raise SnapshotError(f"bad path {name!r} in a manifest")
    return path


@dataclasses.dataclass
class Snapshot:
    path: Path
    manifest: dict

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def files(self) -> dict[str, list]:
        return self.manifest["files"]


def read_snapshot(path: Path, key: str) -> Snapshot | None:
    """The complete snapshot at ``path``, or None when it is incomplete, foreign or invalid."""
    try:
        _check_owned(path)
        complete = path / COMPLETE
        _check_owned(complete)
        with open(complete, encoding="utf-8") as f:
            manifest = json.load(f)
        if (
            not isinstance(manifest, dict)
            or manifest.get("format") != FORMAT
            or manifest.get("version_key") != key
            or not isinstance(manifest.get("files"), dict)
            or not isinstance(manifest.get("published_at"), (int, float))
        ):
            return None
        for name, entry in manifest["files"].items():
            _relative(name)
            if not (isinstance(entry, list) and len(entry) == 4):
                return None
    except (OSError, ValueError, SnapshotError) as error:
        log(f"skipping {path}: {error}")
        return None
    return Snapshot(path, manifest)


def list_snapshots(key_dir: Path, key: str) -> list[Snapshot]:
    """Complete snapshots in ``key_dir``, newest first, quarantined ones included."""
    if not key_dir.is_dir():
        return []
    snapshots = []
    for path in key_dir.iterdir():
        if path.name.startswith(".") or not path.is_dir():
            continue
        snapshot = read_snapshot(path, key)
        if snapshot is not None:
            snapshots.append(snapshot)
    snapshots.sort(key=lambda s: (s.manifest["published_at"], s.name), reverse=True)
    return snapshots


def is_quarantined(snapshot: Snapshot) -> bool:
    return os.path.lexists(snapshot.path / QUARANTINED)


def _copy_file(src: Path, dst: Path, tree: str, entry: list, deadline: float) -> None:
    """Copy one manifest entry, checking its size, owner and sha256, with its mtime and mode.

    ``tree`` is the real path of the snapshot's tree, which ``src`` must not leave.
    """
    size, sha256, mtime_ns, mode = entry
    if time.monotonic() > deadline:
        raise TimeoutError("ran out of time")
    if not os.path.realpath(src).startswith(tree + os.sep):
        raise SnapshotError(f"{src} leaves the snapshot")
    info = _check_owned(src)
    if not stat.S_ISREG(info.st_mode) or info.st_size != size:
        raise SnapshotError(f"{src} does not match its manifest entry")
    digest = hashlib.sha256()
    with open(src, "rb") as fin, open(dst, "xb") as fout:
        while chunk := fin.read(_CHUNK):
            digest.update(chunk)
            fout.write(chunk)
            if time.monotonic() > deadline:
                raise TimeoutError("ran out of time")
    if digest.hexdigest() != sha256:
        raise SnapshotError(f"{src} does not match its sha256")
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
    raise SnapshotError(f"{path} exists and was not made by load")


def _make_cache_dir(path: Path, info: dict) -> None:
    path.mkdir(mode=0o755)
    (path / MARKER).write_text(json.dumps(info), encoding="utf-8")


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


def _usable_snapshot(store: Path, scope: str, node: int, key: str) -> Snapshot | None:
    """The newest complete snapshot of the scope and node index that is not quarantined."""
    key_dir = series_dir(store, scope, node) / key
    check_series(store, key_dir)
    return next((s for s in list_snapshots(key_dir, key) if not is_quarantined(s)), None)


def load_snapshot(
    store: Path, scope: str, node: int, dest: Path, timeout: float, reserve_bytes: int
) -> tuple[str, dict]:
    """Copy the newest usable snapshot of ``scope`` for node index ``node`` to ``dest``.

    Uses a snapshot of node index 0 when node index ``node`` has none. After a warm load,
    :func:`settle_ninja_sources` lets ninja take the loaded builds as current.

    Returns:
        ``"warm:<snapshot name>"`` or ``"cold"``, and a summary of the load. ``dest`` then holds the
        snapshot's caches, or no caches when cold. A ``dest`` that ``load`` did not make and that is
        not empty is left alone, and the load is cold.
    """
    start = time.monotonic()
    deadline = start + timeout
    summary = {"files": 0, "bytes": 0}
    try:
        _remove_cache_dir(dest)
    except (OSError, SnapshotError) as error:
        log(f"using no caches: {error}")
        return "cold", summary
    partial = dest.with_name(f"{dest.name}.partial-{os.getpid()}")
    try:
        key = version_key()
        if key is None:
            raise SnapshotError("cannot tell which snapshots this node can use")
        snapshot = None
        for index in dict.fromkeys((node, 0)):
            snapshot = _usable_snapshot(store, scope, index, key)
            if snapshot is not None:
                summary["node"] = index
                break
        if snapshot is None:
            raise SnapshotError(f"no complete snapshot of {scope} for node index {node} or 0")
        total = sum(entry[0] for entry in snapshot.files.values())
        free = shutil.disk_usage(dest.parent).free
        if free < total + reserve_bytes:
            raise SnapshotError(f"{free} bytes free for a snapshot of {total} bytes")
        _make_cache_dir(partial, {"snapshot": snapshot.name})
        for name in snapshot.files:
            (partial / _relative(name)).parent.mkdir(parents=True, exist_ok=True)
        tree = snapshot.path / TREE
        _check_owned(tree)
        real_tree = os.path.realpath(tree)
        with concurrent.futures.ThreadPoolExecutor(_COPY_WORKERS) as pool:
            _run_all(
                pool,
                [
                    (
                        _copy_file,
                        tree / _relative(name),
                        partial / _relative(name),
                        real_tree,
                        entry,
                        deadline,
                    )
                    for name, entry in snapshot.files.items()
                ],
            )
        os.rename(partial, dest)
        summary.update(files=len(snapshot.files), bytes=total)
        state = f"warm:{snapshot.name}"
    except (OSError, ValueError, SnapshotError, TimeoutError) as error:
        log(f"starting cold: {error}")
        shutil.rmtree(partial, ignore_errors=True)
        summary.pop("node", None)
        _make_cache_dir(dest, {"snapshot": None})
        state = "cold"
    if state != "cold":
        summary["settled_sources"], summary["changed_sources"] = settle_ninja_sources()
    summary["seconds"] = round(time.monotonic() - start, 1)
    return state, summary


def _skipped(relative: PurePosixPath, cache: Cache) -> bool:
    """Whether a snapshot leaves out a path of ``cache``: excluded, a lock or a temporary file."""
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


def collect_files(root: Path, digests: Mapping[str, str]) -> dict[PurePosixPath, Path]:
    """The files that a snapshot of the kernel cache directory ``root`` keeps, by snapshot path."""
    files = {}
    for name, path in cache_dirs(root, digests).items():
        cache = _CACHE_BY_ENV[name]
        if not path.is_dir() or path.is_symlink():
            continue
        base = PurePosixPath(path.relative_to(root).as_posix())
        for parent, dirnames, filenames in os.walk(path):
            dirnames[:] = [d for d in dirnames if not Path(parent, d).is_symlink()]
            for filename in filenames:
                file = Path(parent, filename)
                if file.is_symlink() or not file.is_file():
                    continue
                relative = PurePosixPath(file.relative_to(path).as_posix())
                if not _skipped(relative, cache):
                    files[base / relative] = file
    return files


def _store_file(
    src: Path, dst: Path, previous: Snapshot | None, relative: str, deadline: float
) -> tuple[list, bool]:
    """Copy ``src`` into a snapshot, or hard-link the previous snapshot's identical file.

    Returns:
        The file's manifest entry and whether it was linked.
    """
    info = os.stat(src)
    digest = hashlib.sha256()
    with open(src, "rb") as f:
        while chunk := f.read(_CHUNK):
            digest.update(chunk)
            if time.monotonic() > deadline:
                raise TimeoutError("ran out of time")
    entry = [info.st_size, digest.hexdigest(), info.st_mtime_ns, stat.S_IMODE(info.st_mode)]
    old = previous.files.get(relative) if previous else None
    if old is not None and old[:2] == entry[:2]:
        try:
            os.link(previous.path / TREE / relative, dst)
            return entry, True
        except OSError:
            pass
    shutil.copyfile(src, dst)
    os.chmod(dst, 0o444)
    return entry, False


def _link_duplicates(tree: Path, entries: dict[str, list]) -> set[str]:
    """Hard-link the files of ``tree`` that have the same contents, such as the builds of ranks.

    Returns:
        The paths that now share the file of another path.
    """
    first: dict[tuple[int, str], Path] = {}
    linked = set()
    for relative in sorted(entries):
        path = tree / relative
        target = first.setdefault(tuple(entries[relative][:2]), path)
        if target == path or os.stat(target).st_ino == os.stat(path).st_ino:
            continue
        link = path.with_name(f".{path.name}.{os.getpid()}.link")
        try:
            os.link(target, link)
            os.replace(link, path)
        except OSError as error:
            log(f"cannot link {path} to {target}: {error}")
            link.unlink(missing_ok=True)
            continue
        linked.add(relative)
    return linked


def store_snapshot(
    store: Path,
    scope: str,
    node: int,
    name: str,
    source: Path,
    restored: str | None,
    commit: str,
    keep: int,
    max_bytes: int,
    timeout: float,
) -> bool:
    """Store the kernel cache directory ``source`` as snapshot ``name`` of the scope and node index.

    A snapshot of more than ``max_bytes`` bytes is not stored, and the snapshots of the scope and
    node index are quarantined instead, so that the next run on it starts afresh.

    Returns:
        Whether this call stored the snapshot.
    """
    start = time.monotonic()
    deadline = start + timeout
    key = version_key()
    if key is None:
        log("not storing: cannot tell which snapshots this node can use")
        return False
    name = safe_name(name)
    key_dir = series_dir(store, scope, node) / key
    check_series(store, key_dir)
    key_dir.mkdir(mode=0o755, parents=True, exist_ok=True)
    check_series(store, key_dir)
    snapshots = list_snapshots(key_dir, key)
    if any(s.name == name for s in snapshots):
        log(f"not storing: {key_dir / name} exists")
        return False
    previous = next((s for s in snapshots if s.name == restored), None)
    if previous is None:
        previous = next((s for s in snapshots if not is_quarantined(s)), None)
    files = collect_files(source, source_digests())
    total = sum(os.stat(path).st_size for path in files.values())
    if total > max_bytes:
        log(f"not storing {total} bytes, more than {max_bytes}; quarantining {key_dir}")
        quarantine(snapshots, f"the next snapshot would hold {total} bytes")
        return False
    incoming = key_dir / f".incoming-{name}-{socket.gethostname()}-{os.getpid()}"
    try:
        (incoming / TREE).mkdir(mode=0o755, parents=True)
        for relative in files:
            (incoming / TREE / relative).parent.mkdir(mode=0o755, parents=True, exist_ok=True)
        with concurrent.futures.ThreadPoolExecutor(_COPY_WORKERS) as pool:
            results = _run_all(
                pool,
                [
                    (
                        _store_file,
                        src,
                        incoming / TREE / relative,
                        previous,
                        relative.as_posix(),
                        deadline,
                    )
                    for relative, src in files.items()
                ],
            )
        manifest_files = {r.as_posix(): entry for r, (entry, _) in zip(files, results)}
        was_linked = {r.as_posix(): linked for r, (_, linked) in zip(files, results)}
        for relative in _link_duplicates(incoming / TREE, manifest_files):
            was_linked[relative] = True
        linked = sum(was_linked.values())
        new_bytes = sum(manifest_files[r][0] for r, link in was_linked.items() if not link)
        restored_previous = previous is not None and previous.name == restored
        manifest = {
            "format": FORMAT,
            "name": name,
            "scope": scope,
            "node": node,
            "version_key": key,
            "distributions": _distribution_versions(),
            "commit": commit,
            "host": socket.gethostname(),
            "published_at": time.time(),
            "restored_from": previous.name if restored_previous else None,
            "generation": previous.manifest.get("generation", 0) + 1 if restored_previous else 0,
            "total_bytes": total,
            "new_bytes": new_bytes,
            "files": dict(sorted(manifest_files.items())),
        }
        complete = incoming / COMPLETE
        complete.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
        os.chmod(complete, 0o444)
        try:
            os.rename(incoming, key_dir / name)
        except OSError as error:
            if error.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                raise
            log(f"not storing: another job stored {key_dir / name} first")
            _remove_tree(incoming)
            return False
    except (OSError, SnapshotError, TimeoutError) as error:
        log(f"not storing: {error}")
        _remove_tree(incoming)
        return False
    log(
        f"stored {key_dir / name}: {len(files)} files, {total} bytes, {linked} files linked, "
        f"{new_bytes} new bytes, generation {manifest['generation']}, "
        f"{time.monotonic() - start:.1f} s"
    )
    prune(store, scope, node, keep)
    return True


def _remove_tree(path: Path) -> None:
    """Remove a snapshot directory; its read-only files need a writable directory only."""
    shutil.rmtree(path, ignore_errors=True)


def prune(store: Path, scope: str, node: int, keep: int) -> None:
    """Remove all but the newest ``keep`` snapshots of the scope and node index, and leftovers.

    The count spans version keys, so that the snapshots of dependency versions that runs no longer
    install go as new snapshots come. Leftovers are unfinished or removed snapshots older than a
    day.
    """
    series = series_dir(store, scope, node)
    key_dirs = [
        path
        for path in sorted(series.iterdir())
        if not path.name.startswith(".") and path.is_dir() and not path.is_symlink()
    ]
    snapshots = [
        snapshot for key_dir in key_dirs for snapshot in list_snapshots(key_dir, key_dir.name)
    ]
    snapshots.sort(key=lambda s: (s.manifest["published_at"], s.name), reverse=True)
    for snapshot in snapshots[keep:]:
        doomed = snapshot.path.parent / f".deleting-{snapshot.name}-{os.getpid()}"
        try:
            os.rename(snapshot.path, doomed)
        except OSError as error:
            log(f"cannot remove {snapshot.path}: {error}")
            continue
        _remove_tree(doomed)
    cutoff = time.time() - 24 * 3600
    for key_dir in key_dirs:
        for path in key_dir.iterdir():
            complete = (path / COMPLETE).is_file()
            try:
                old = os.lstat(path).st_mtime < cutoff
            except OSError:
                continue
            if old and (path.name.startswith(".") or not complete) and path.is_dir():
                _remove_tree(path)


def quarantine(snapshots: list[Snapshot], reason: str) -> None:
    """Mark ``snapshots`` so that no later load uses them."""
    record = json.dumps({"reason": reason, "at": time.time(), "host": socket.gethostname()})
    for snapshot in snapshots:
        if is_quarantined(snapshot):
            continue
        try:
            (snapshot.path / QUARANTINED).write_text(record, encoding="utf-8")
            log(f"quarantined {snapshot.path}: {reason}")
        except OSError as error:
            log(f"cannot quarantine {snapshot.path}: {error}")


def scope_snapshots(store: Path, scope: str, key: str) -> list[Snapshot]:
    """The complete snapshots of every node index of ``scope`` under version key ``key``."""
    root = scope_root(store, scope)
    if not root.is_dir():
        return []
    snapshots = []
    for series in sorted(root.iterdir()):
        if not re.fullmatch(r"node-\d+", series.name) or series.is_symlink():
            continue
        key_dir = series / key
        check_series(store, key_dir)
        snapshots += list_snapshots(key_dir, key)
    return snapshots


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    def series_args(sub: argparse.ArgumentParser, node: bool = True) -> None:
        sub.add_argument("--store", type=Path, required=True, help="Directory of the snapshots.")
        sub.add_argument(
            "--scope", required=True, help="Name of the runs whose snapshots to use, e.g. a stage."
        )
        if node:
            sub.add_argument(
                "--node-index",
                type=int,
                default=0,
                help="Index of this node in the job, which has a series of snapshots of its own.",
            )
            sub.add_argument(
                "--dir",
                type=Path,
                default=os.environ.get(KERNEL_CACHE_DIR_ENV) or None,
                help=f"Kernel cache directory; ${KERNEL_CACHE_DIR_ENV} by default.",
            )

    sub = commands.add_parser("load", help="Copy the newest usable snapshot into the directory.")
    series_args(sub)
    sub.add_argument("--timeout", type=float, default=600.0, help="Seconds before going cold.")
    sub.add_argument(
        "--reserve-bytes", type=int, default=4 << 30, help="Free bytes to leave on the disk."
    )
    sub.add_argument("--summary", type=Path, help="Write a JSON summary of the load here.")

    sub = commands.add_parser("store", help="Store the directory as a new snapshot.")
    series_args(sub)
    sub.add_argument("--name", required=True, help="Snapshot name, starting with the build.")
    sub.add_argument("--restored", default="", help="Snapshot that load printed, if any.")
    sub.add_argument("--commit", default="", help="Commit that the run tested.")
    sub.add_argument("--keep", type=int, default=DEFAULT_KEEP)
    sub.add_argument("--max-bytes", type=int, default=DEFAULT_MAX_BYTES)
    sub.add_argument("--timeout", type=float, default=1200.0)

    sub = commands.add_parser("quarantine", help="Keep later loads from using snapshots.")
    series_args(sub, node=False)
    which = sub.add_mutually_exclusive_group(required=True)
    which.add_argument("--name", help="Snapshot to quarantine, of every node index.")
    which.add_argument("--all", action="store_true", help="Quarantine every snapshot.")
    sub.add_argument("--reason", default="", help="Why, for the record.")
    args = parser.parse_args(argv)
    if getattr(args, "keep", 1) < 1:
        parser.error("--keep must be at least 1")
    if getattr(args, "node_index", 0) < 0:
        parser.error("--node-index must not be negative")
    if args.command in ("load", "store") and args.dir is None:
        parser.error(f"--dir is required when {KERNEL_CACHE_DIR_ENV} is not set")
    return args


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    # Directories and files that others can write to are refused when read back.
    os.umask(0o022)
    if args.command == "load":
        state, summary = load_snapshot(
            args.store, args.scope, args.node_index, args.dir, args.timeout, args.reserve_bytes
        )
        log(f"load: {state}, {summary}")
        if args.summary:
            args.summary.write_text(json.dumps({"state": state, **summary}), encoding="utf-8")
        print(state)
        return 0
    if args.command == "store":
        restored = args.restored.removeprefix("warm:") if args.restored != "cold" else ""
        try:
            stored = store_snapshot(
                args.store,
                args.scope,
                args.node_index,
                args.name,
                args.dir,
                restored or None,
                args.commit,
                args.keep,
                args.max_bytes,
                args.timeout,
            )
        except (OSError, ValueError, SnapshotError) as error:
            log(f"not storing: {error}")
            stored = False
        return 0 if stored else 1
    key = version_key()
    if key is None:
        log("not quarantining: cannot tell which snapshots this node uses")
        return 1
    try:
        snapshots = scope_snapshots(args.store, args.scope, key)
    except (OSError, ValueError, SnapshotError) as error:
        log(f"not quarantining: {error}")
        return 1
    if not args.all:
        snapshots = [s for s in snapshots if s.name == args.name]
    quarantine(snapshots, args.reason)
    return 0


if __name__ == "__main__":
    sys.exit(main())
