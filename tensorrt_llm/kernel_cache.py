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
``<dir>``, except those whose variables the user set. :class:`CacheLayout` gives the directory of
each cache. ``load``, ``store``, MPI pools and ``trtllm-llmapi-launch`` use it too, so that they
agree with the processes. Each of these caches keys a kernel by what
the kernel was built from, or keeps it under a directory named after the rest
(:attr:`Cache.sources`). The compile commands of the FlashInfer builds name the rest
(:func:`mark_flashinfer_inputs`). A cache keeps its own directory when a variable is set that
changes its builds but that no key names (:attr:`Cache.unkeyed_env`). Another TensorRT-LLM version
can therefore reuse ``<dir>`` at the same path (some caches record absolute paths), given the same
GPU architecture, CUDA version, Python ABI and JIT library versions.

Run as a script, the module shares such directories between jobs through a store, which keeps one
pool of kernel units that jobs load and add to, whatever they run and on whichever node:
``<store>/layout-2/<architecture>-<Python ABI>/<cache>/<type key>/``. A unit is what one build
makes and a load copies whole (:func:`unit_key`), such as a Triton kernel's directory. The type key
names what the cache's own keys leave out (:attr:`Cache.pool_key`), so an upgrade of one library
starts afresh only the units of its caches.

* ``load`` replaces the directory with a copy of every unit of the pool's types for this node and
  prints ``warm:<name>``, where ``<name>`` is the newest run that added units of them. Without
  units, it leaves the directory empty and prints ``cold``. Either way, the directory is then one
  that ``load`` may replace again. After it copies FlashInfer builds, it gives the installed files
  that they compile an old mtime (:func:`settle_ninja_sources`). A process then gives the
  FlashInfer builds of its workspace that are older than the install an older mtime still, so that
  ninja rebuilds them, unless a load for the same installed files, after their install, made the
  workspace's directory (:func:`expire_old_builds`). It does not load a type whose processes use
  another directory (:attr:`CacheDir.loadable`).
* ``store`` adds the units of the directory that the pool lacks, in a record of the job's own, and
  lists the units of the pool that the job read, which loads do not read. It does not add again a
  unit that the load copied and that a prune or a quarantine removed since, also when a library
  moved the mtime of a file of it: the contents then tell the copy from a build. Of the objects that
  the load found missing or damaged, it writes again those that the job built with the same
  contents, and removes the other damaged ones. It removes nothing else. A unit whose origin it
  cannot tell, from the load or from the job, is not added. A type is not stored when a directory
  of it cannot be listed, or when its processes use another directory.
* ``prune`` removes from every type of the store the units that no job added or read in the last
  ``--keep-days`` days, unless another prune did so in the last hour or so, and the units whose
  objects are missing, which a later store can add again, and the quarantined records older than
  ``--keep-days``. Nothing else removes units, so a store that no job prunes only grows.
* ``quarantine`` keeps later loads from using the units that the jobs of one run added to any type
  of the store.
* ``usage`` reports which of the files that ``load`` copied the processes read since, and which
  they added.

Jobs on any number of hosts can load, store and prune one store at the same time, without locks:

* A job writes each file of the pool under a temporary name, then links or renames it into place.
  Other jobs thus see all of the file or none of it. No file changes in place.
* An object keeps the contents of a file under their sha256. Of the jobs that store the same
  contents at the same time, the first keeps its object. Only an object whose contents do not
  match their sha256 is replaced.
* Each job writes records of its own, each after the objects that it names.
* Of the jobs that prune at the same time, one prunes a type. Two prunes of a type start an hour
  apart at least.
* A prune removes an object only when no record named it for a day (:data:`GRACE_SECONDS`). A load
  that read a record before a prune thus still finds the objects of the record.
* A store can name an object again while a prune removes it. The prune therefore renames each
  object first. It puts the object back if a record that it reads after the rename names it, or if
  the object changed since. The store writes each object again that it finds missing after it
  wrote its record.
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
import importlib.util
import json
import os
import re
import shlex
import shutil
import socket
import stat
import subprocess  # nosec B404 - runs nvidia-smi with a fixed argv, no shell
import sys
import sysconfig
import threading
import time
import traceback
from collections.abc import Callable, Collection, Iterable, Mapping, MutableMapping
from pathlib import Path, PurePosixPath
from types import ModuleType
from typing import BinaryIO, TypeVar

#: Names the directory of the kernel cache.
KERNEL_CACHE_DIR_ENV = "TRTLLM_KERNEL_CACHE_DIR"
#: Lists, as JSON, the cache variables that :func:`configure` set and their values. Child processes
#: inherit it with them (:func:`managed`).
MANAGED_ENV = "TRTLLM_KERNEL_CACHE_MANAGED"
#: Lists, as JSON, the cache variables that the overrides of an MPI pool gave and their values. The
#: workers and their child processes keep these values (:func:`disown`).
EXPLICIT_ENV = "TRTLLM_KERNEL_CACHE_EXPLICIT"
#: Names the directory with the caches of ``tensorrt_llm._bootstrap`` (:data:`UNIFIED_PATHS`).
UNIFIED_CACHE_DIR_ENV = "TRTLLM_CACHE_DIR"
#: Names the node-local directory with a Triton and an Inductor cache for each process
#: (``tensorrt_llm._local_cache``).
LOCAL_CACHE_DIR_ENV = "TRTLLM_LOCAL_CACHE_DIR"
#: Names the directory through which processes share DeepGEMM builds (``tensorrt_llm._jit_share``).
SHARE_DIR_ENV = "TLLM_JIT_SHARE_DIR"
#: ``"1"`` when :data:`SHARE_DIR_ENV` is the directory of the launch, which holds no DeepGEMM cache.
SHARE_DEFAULT_ENV = "TLLM_JIT_SHARE_DEFAULT"
#: Names the FlashInfer workspace, in whose ``.cache/flashinfer`` FlashInfer keeps its builds.
FLASHINFER_ENV = "FLASHINFER_WORKSPACE_BASE"
#: ``"1"`` when :data:`FLASHINFER_ENV` is a workspace ``rank-<n>`` that ``trtllm-llmapi-launch`` or
#: an MPI pool locked for the process.
FLASHINFER_SLOT_ENV = "TRTLLM_FLASHINFER_WORKSPACE_MANAGED"
#: ``"0"`` makes the ranks of ``trtllm-llmapi-launch``, or the workers of an MPI pool, share one
#: FlashInfer workspace.
FLASHINFER_PER_PROCESS_ENV = "TRTLLM_FLASHINFER_WORKSPACE_PER_PROCESS"
#: Directory of the FlashInfer workspaces ``rank-<n>`` when no other directory applies.
FLASHINFER_SLOT_ROOT = "~/.cache/tensorrt_llm/flashinfer"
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
#: Name prefix that a prune gives an object before it removes the object (:func:`prune_pool`).
PRUNED = ".pruned-"
#: Marks a kernel cache directory that ``load`` made, which a later ``load`` may replace.
MARKER = ".trtllm_kernel_cache.json"
#: Key of :data:`MARKER` that gives, for each distribution of :attr:`Cache.ninja_sources`, the
#: digest of the installed files that the load was for (:func:`_distribution_files`).
MARKER_SOURCES = "ninja_sources"
#: Lists, by type, the digest of each unit that ``load`` copied (:func:`_unit_digest`), in the
#: kernel cache directory beside :data:`MARKER`.
COPIED_UNITS = ".trtllm_kernel_cache_copied.json"
#: Variables that NVCC reads besides its command line: options before and after it, and the host
#: compiler. ``"nvcc"`` in :attr:`Cache.pool_key` names them (:func:`nvcc_digest`).
NVCC_ENV = ("NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS", "NVCC_CCBIN")
#: The CUDA toolkit whose version the ``"cuda"`` entry of a type key gives when ``CUDA_VERSION`` is
#: not set (:func:`_cuda_version`). :func:`nvcc_digest` names the toolkit of an NVCC that is not
#: in this one.
CUDA_TOOLKIT = "/usr/local/cuda"
#: Macro that :func:`mark_flashinfer_inputs` defines in the compile commands of FlashInfer.
FLASHINFER_INPUTS_MACRO = "TRTLLM_FLASHINFER_INPUTS"
#: Variables whose flags FlashInfer adds to its C++ and CUDA compile commands.
FLASHINFER_FLAGS_ENV = ("FLASHINFER_EXTRA_CFLAGS", "FLASHINFER_EXTRA_CUDAFLAGS")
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
#: Installed files per distribution that :func:`_install_state` checks for :data:`SOURCE_MTIME`.
_SETTLED_SAMPLE = 32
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
        sources: Paths in the RECORD of the installed ``tensorrt_llm`` wheel, or the starts of
            paths, whose files the cache's key does not fully cover. The cache then lives under a
            directory named after a digest of those files (:func:`source_digests`), and the store
            keeps only that directory. With ``"nvcc"`` in ``pool_key``, the name also gives the
            :func:`nvcc_digest` of the process when it is not ``"none"``, so processes with other
            NVCC variables, or with an NVCC of another toolkit, use other directories.
        unkeyed_env: Variables that change what the cache's builds make, but that no key names.
            :func:`configure` does not set the cache when one of them is set.
        create: The library does not use the directory unless it exists, so :func:`configure`
            makes it.
        exclude: Paths under ``subdir`` that the store does not keep.
        ninja_sources: Distributions whose installed files the cache's ninja builds compile. pip
            gives the files it installs the install time as mtime, which makes ninja rebuild every
            loaded output, so a load that copies builds of the cache gives their files
            :data:`SOURCE_MTIME`. The type key of
            the cache names a digest of the files that the RECORD of each one lists
            (:func:`_distribution_files`), so a loaded build was compiled from the same files, also
            when two builds of a distribution have the same version.
        pool_key: What the type key of the cache's units names besides the GPU architecture, the
            Python ABI, the digest of ``sources`` and the files of ``ninja_sources``:
            ``"cuda"`` (the CUDA version), ``"driver"`` (the GPU driver version), ``"nvcc"`` (the
            NVCC variables and the toolkit of NVCC of the process, :func:`nvcc_digest`, for a cache
            that NVCC compiles),
            distributions of :data:`VERSIONED_DISTRIBUTIONS`, or ``"<distribution>-files"``, the
            digest of the files that the RECORD of one of them lists.
        node_files: Names of files, at any depth, that describe the cache of one node rather than
            a kernel, which the store leaves out.
        build_dirs: Each directory of the cache holds the files of one build, which is then a unit
            (:func:`unit_key`). The library uses an output of a ninja build when the output
            exists, without ninja, so the store leaves out a unit with an output that ninja did
            not finish (:func:`_ninja_finished`).
        local: ``TRTLLM_LOCAL_CACHE_DIR`` gives each process a directory of its own for the cache
            (``tensorrt_llm._local_cache``).
        share: A ``TLLM_JIT_SHARE_DIR`` that the user sets holds the cache in ``subdir``
            (``tensorrt_llm._jit_share``).
    """

    env: str
    subdir: str
    sources: tuple[str, ...] = ()
    unkeyed_env: tuple[str, ...] = ()
    create: bool = False
    exclude: tuple[str, ...] = ()
    ninja_sources: tuple[str, ...] = ()
    pool_key: tuple[str, ...] = ("cuda",)
    node_files: tuple[str, ...] = ()
    build_dirs: bool = False
    local: bool = False
    share: bool = False


#: The caches of the kernel cache directory. Each one's key covers what the cached code was built
#: from, except where ``sources`` adds the rest.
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
    Cache("TRITON_CACHE_DIR", "triton", pool_key=("cuda", "triton"), local=True),
    # Keys: graph or generated source, torch version and configuration.
    Cache("TORCHINDUCTOR_CACHE_DIR", "inductor", pool_key=("cuda", "torch", "triton"), local=True),
    # Ninja builds of the sources of FlashInfer and TVM FFI, whose versions are in the type key;
    # CuTe DSL kernels keyed by their sources; downloaded cubins checked by sha256. The ranks of
    # trtllm-llmapi-launch and the workers of an MPI pool each lock a workspace of their own,
    # rank-<n>, in this directory, as they do in the one of TRTLLM_CACHE_DIR. flashinfer_jit.log
    # logs the builds of one node. The compile commands name the installed files and the NVCC
    # variables (mark_flashinfer_inputs), so ninja rebuilds a build that other ones made.
    Cache(
        "FLASHINFER_WORKSPACE_BASE",
        "flashinfer",
        ninja_sources=("flashinfer-python", "apache-tvm-ffi"),
        pool_key=("cuda", "torch", "flashinfer-python", "apache-tvm-ffi", "nvcc"),
        node_files=("flashinfer_jit.log",),
    ),
    # The CUDA driver's PTX cache, keyed by PTX, driver and GPU. .metadata holds the size of the
    # node's cache and .gclock locks its eviction.
    Cache("CUDA_CACHE_PATH", "cuda", pool_key=("driver",), node_files=(".metadata", ".gclock")),
    # Edits to the headers can keep a kernel's key.
    Cache(
        "TRTLLM_GEN_JIT_CACHE_DIR",
        "trtllm_gen",
        sources=("tensorrt_llm/include/trtllm_gen_kernels/",),
    ),
    # The key covers the deep_gemm headers, but the CUTLASS headers only by their version, and
    # the NVCC variables not at all.
    Cache(
        "DG_JIT_CACHE_DIR",
        "deep_gemm",
        sources=("tensorrt_llm/deep_gemm/include/",),
        pool_key=("cuda", "nvcc"),
        share=True,
    ),
    # The DeepGEMM of the TensorRT-LLM library for SM90 keys a kernel by its GEMM shape only. Its
    # kernels compile the deep_gemm and CUDA headers in the include directory of the wheel, and
    # compiler.cuh there holds the compile flags of the library. With TRTLLM_DG_JIT_USE_NVCC, the
    # NVCC of CUDA_HOME or PATH compiles them (nvcc_digest). tmp/ holds the files of compiles that
    # did not end.
    Cache(
        "TRTLLM_DG_CACHE_DIR",
        "trtllm_deep_gemm",
        sources=("tensorrt_llm/include/deep_gemm/", "tensorrt_llm/include/cuda_"),
        unkeyed_env=("TRTLLM_DG_NVCC_COMPILER",),
        exclude=("tmp",),
        pool_key=("cuda", "nvcc"),
    ),
    # The JIT builds of the sparse attention of MiniMax-M3. fmha_sm100 keys its builds by its own
    # sources, but not by its CUTLASS headers, and uses a library that exists without ninja.
    # prefill_bf16x keys them by each file that the compiler read, except the files of the CUDA
    # toolkit and of the host compiler. Both read their CUTLASS headers from CUTLASS_ROOT when it
    # is set, and prefill_bf16x also from CUTLASS_PATH.
    Cache(
        "MINFER_FMHA_CACHE_DIR",
        "minfer_fmha",
        sources=("fmha_sm100/", "fmha_sm100_prefill_bf16x/"),
        unkeyed_env=("CUTLASS_ROOT", "CUTLASS_PATH"),
        pool_key=("cuda", "apache-tvm-ffi", "apache-tvm-ffi-files", "nvcc"),
        build_dirs=True,
    ),
    # PyTorch's NVRTC kernels (jiterator), keyed by the SHA-1 of their code, the GPU architecture
    # and the NVRTC version. PyTorch does not cache them when the directory is missing.
    Cache("PYTORCH_KERNEL_CACHE_PATH", "torch_kernels", create=True, pool_key=("cuda", "torch")),
)
_CACHE_BY_ENV = {cache.env: cache for cache in CACHES}
#: The distributions of :attr:`Cache.ninja_sources`.
_NINJA_SOURCES = tuple(sorted({name for cache in CACHES for name in cache.ninja_sources}))
#: The distributions whose files a type key names: those of :attr:`Cache.ninja_sources`, and those
#: of the ``"<distribution>-files"`` entries of :attr:`Cache.pool_key`.
_FILES_KEYED = tuple(
    sorted(
        set(_NINJA_SOURCES)
        | {
            name.removesuffix("-files")
            for cache in CACHES
            for name in cache.pool_key
            if name.endswith("-files")
        }
    )
)

#: Path in ``TRTLLM_CACHE_DIR`` of each variable that ``tensorrt_llm._bootstrap`` sets when the
#: variable is unset.
UNIFIED_PATHS = {
    "TLLM_AUTOTUNER_CACHE_PATH": "autotuner/cache.json",
    "TORCHINDUCTOR_CACHE_DIR": "inductor",
    "TRITON_CACHE_DIR": "triton",
    "TORCH_EXTENSIONS_DIR": "torch_extensions",
    "FLASHINFER_WORKSPACE_BASE": "flashinfer",
    "CUTE_DSL_CACHE_DIR": "cute_dsl",
    "DG_JIT_CACHE_DIR": "deep_gemm",
    "TRTLLM_DG_CACHE_DIR": "trtllm_deep_gemm",
    "TRTLLM_GEN_JIT_CACHE_DIR": "trtllm_gen",
    "CUDA_CACHE_PATH": "cuda",
}

#: What gives the directory of a cache (:attr:`CacheDir.owner`), in the order of
#: :class:`CacheLayout`.
USER = "user"
KERNEL_CACHE = "kernel_cache"
SLOT = "slot"
LOCAL = "local"
SHARE = "share"
UNIFIED = "unified"
DEFAULT = "default"

#: Cache variables of ``TRTLLM_CACHE_DIR`` (``tensorrt_llm._bootstrap``) that the kernel cache
#: directory does not hold, with the reason.
NOT_KEPT = {
    "TLLM_AUTOTUNER_CACHE_PATH": (
        "AutoTuner results: most tuned ops need every rank to pick the same tactic, and the nodes "
        "of a job load the store at different times"
    ),
    "TORCH_EXTENSIONS_DIR": "ninja rebuilds an extension only when its sources are newer",
    "CUTE_DSL_CACHE_DIR": "its key is not checked; TRTLLM_CUTE_DSL_CACHE_DIR keeps the compiles",
}


class StoreError(Exception):
    """A store, or a part of it, that cannot be used."""


class BadObject(StoreError):
    """An object of the pool that is missing or whose contents do not match its record."""


def log(message: str) -> None:
    print(f"[kernel_cache] {message}", file=sys.stderr, flush=True)


def unified_paths(root: str) -> dict[str, str]:
    """The value that ``TRTLLM_CACHE_DIR=<root>`` gives each variable of :data:`UNIFIED_PATHS`."""
    root = os.path.expanduser(root)
    return {name: os.path.join(root, *path.split("/")) for name, path in UNIFIED_PATHS.items()}


def _nvcc_toolkit(environ: Mapping[str, str]) -> tuple[str, str] | None:
    """Real paths of the CUDA toolkit whose NVCC the builds run, and of that NVCC.

    fmha_sm100 and the DeepGEMM of the TensorRT-LLM library run ``$CUDA_HOME/bin/nvcc``, and
    without ``CUDA_HOME`` the ``nvcc`` on ``PATH``. The result is None when neither gives an NVCC.
    """
    home = environ.get("CUDA_HOME")
    if home:
        toolkit = os.path.realpath(home)
        return toolkit, os.path.join(toolkit, "bin", "nvcc")
    nvcc = shutil.which("nvcc", path=environ.get("PATH", os.defpath))
    if not nvcc:
        return None
    nvcc = os.path.realpath(nvcc)
    return os.path.dirname(os.path.dirname(nvcc)), nvcc


def _toolkit_version(toolkit: str, nvcc: str) -> str:
    """A digest of the version of ``toolkit``: of its ``version.json``, or else of ``nvcc``.

    When neither file can be read, the size and mtime of ``nvcc`` give the version. Without
    ``nvcc``, no build can run with the toolkit, and the result is ``"none"``.
    """
    for path in (os.path.join(toolkit, "version.json"), nvcc):
        try:
            return hashlib.sha256(Path(path).read_bytes()).hexdigest()
        except OSError:
            continue
    try:
        status = os.stat(nvcc)
    except OSError:
        return "none"
    return f"{status.st_size} {status.st_mtime_ns}"


def nvcc_digest(environ: Mapping[str, str]) -> str:
    """A digest of what NVCC reads besides its command line, or ``"none"`` for the defaults.

    The digest names the :data:`NVCC_ENV` variables that ``environ`` sets. It also names the
    toolkit of NVCC (:func:`_nvcc_toolkit`) when that is not :data:`CUDA_TOOLKIT`, with a digest
    of its version (:func:`_toolkit_version`), as the ``"cuda"`` entry of a type key does not give
    the version of such a toolkit.
    """
    values = {name: environ[name] for name in NVCC_ENV if environ.get(name)}
    found = _nvcc_toolkit(environ)
    if found is not None and found[0] != os.path.realpath(CUDA_TOOLKIT):
        toolkit, nvcc = found
        values["toolkit"] = f"{toolkit} {_toolkit_version(toolkit, nvcc)}"
    if not values:
        return "none"
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()[:16]


def _replace_flag(value: str, prefix: str, flag: str) -> str:
    """The flags of ``value`` without those that start with ``prefix``, and then ``flag``.

    The flags are split as FlashInfer splits them: by :func:`shlex.split`, or at whitespace when
    that fails.
    """
    try:
        flags = shlex.split(value)
    except ValueError:
        return " ".join([f for f in value.split() if not f.startswith(prefix)] + [flag])
    return shlex.join([f for f in flags if not f.startswith(prefix)] + [flag])


def mark_flashinfer_inputs(environ: MutableMapping[str, str] | None = None) -> str | None:
    """Name, in the compile commands of FlashInfer, the inputs that these commands leave out.

    Ninja rebuilds an output when its command changes or when an input is newer. The commands of
    the FlashInfer builds do not name the contents of the installed files that they compile, which
    another install of the same version can change without a newer file, or the :data:`NVCC_ENV`
    variables. With ``$TRTLLM_KERNEL_CACHE_DIR``, or with a definition from a parent process, this
    function defines :data:`FLASHINFER_INPUTS_MACRO` in :data:`FLASHINFER_FLAGS_ENV` as a digest of
    these files and of the :func:`nvcc_digest`. It replaces an earlier definition. A process then
    keeps a build of a workspace, loaded or not, only when the same installed files and NVCC
    variables made it.

    Returns:
        The digest, or None when the function defines nothing.
    """
    environ = os.environ if environ is None else environ
    prefix = f"-D{FLASHINFER_INPUTS_MACRO}="
    if not environ.get(KERNEL_CACHE_DIR_ENV) and not any(
        prefix in environ.get(name, "") for name in FLASHINFER_FLAGS_ENV
    ):
        return None
    inputs = {f"{name}-files": _distribution_files(name) for name in _NINJA_SOURCES}
    inputs["nvcc"] = nvcc_digest(environ)
    digest = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()[:16]
    for name in FLASHINFER_FLAGS_ENV:
        environ[name] = _replace_flag(environ.get(name, ""), prefix, prefix + digest)
    return digest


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


def _imported_from(rows: list[tuple[Path, str, str]], sources: tuple[str, ...]) -> bool:
    """Whether Python imports each top-level package of ``sources`` from the RECORD's directory.

    ``rows`` are the files of the installed ``tensorrt_llm`` wheel (:func:`_record_rows`). The
    caller of :func:`source_digests` checks the ``tensorrt_llm`` package itself.
    """
    for top in {source.split("/", 1)[0] for source in sources} - {"tensorrt_llm"}:
        installed = next((path for path, name, _ in rows if name == f"{top}/__init__.py"), None)
        try:
            spec = importlib.util.find_spec(top)
        except (ImportError, ValueError):
            return False
        if (
            installed is None
            or spec is None
            or not spec.origin
            or os.path.realpath(spec.origin) != os.path.realpath(installed)
        ):
            return False
    return True


def source_digests(package_dir: Path | None = None) -> dict[str, str]:
    """Digest of the files of the :attr:`Cache.sources` of each cache, by variable name.

    The digest names each file's path and the sha256 that the RECORD of the installed wheel lists
    for it, so no file is read. Bytecode caches are left out, as pip writes them at install time. A
    cache gets no digest when the RECORD lists no file of its sources, for instance after a source
    install, or when Python imports a package of them from another directory.

    Args:
        package_dir: The ``tensorrt_llm`` package that the caller uses. The digests are empty when
            the installed distribution does not provide it.
    """
    rows = sorted(
        (row for row in _record_rows("tensorrt_llm", package_dir) if "/__pycache__/" not in row[1]),
        key=lambda row: row[1],
    )
    digests = {}
    for cache in CACHES:
        if not cache.sources or not _imported_from(rows, cache.sources):
            continue
        files = [
            f"{name}\0{recorded}\n" for _, name, recorded in rows if name.startswith(cache.sources)
        ]
        if files:
            digests[cache.env] = hashlib.sha256("".join(files).encode()).hexdigest()[:16]
    return digests


def _recorded(environ: Mapping[str, str], record: str) -> dict[str, str]:
    """The cache variables that the JSON of the variable ``record`` lists and that keep the value."""
    try:
        found = json.loads(environ.get(record) or "{}")
    except ValueError:
        return {}
    if not isinstance(found, dict):
        return {}
    return {
        name: value
        for name, value in found.items()
        if name in _CACHE_BY_ENV and isinstance(value, str) and environ.get(name) == value
    }


def managed(environ: Mapping[str, str]) -> dict[str, str]:
    """The cache variables of ``environ`` that still have the value that :func:`configure` gave them.

    A :func:`configure` of this process or of a parent process gave them, maybe from another
    kernel cache directory (:data:`MANAGED_ENV`).
    """
    return _recorded(environ, MANAGED_ENV)


def explicit_values(environ: Mapping[str, str]) -> dict[str, str]:
    """The cache variables of ``environ`` that still have the value of a :func:`disown` caller.

    The overrides of an MPI pool in this process or in a parent process gave these values
    (:data:`EXPLICIT_ENV`).
    """
    return _recorded(environ, EXPLICIT_ENV)


def disown(environ: MutableMapping[str, str], names: Collection[str]) -> None:
    """Record that the caller gave the cache variables ``names`` of ``environ`` their values.

    The processes of ``environ`` and their child processes then keep these values (:data:`USER`),
    also when a value is equal to one that TensorRT-LLM gives. :data:`EXPLICIT_ENV` lists the
    values, and :data:`MANAGED_ENV` does not (:func:`managed`). An empty value counts as unset.
    """
    names = [name for name in names if name in _CACHE_BY_ENV]
    given = explicit_values(environ)
    for name in names:
        if environ.get(name):
            given[name] = environ[name]
        else:
            given.pop(name, None)
    if given:
        environ[EXPLICIT_ENV] = json.dumps(given, sort_keys=True)
    else:
        environ.pop(EXPLICIT_ENV, None)
    try:
        found = json.loads(environ.get(MANAGED_ENV) or "{}")
    except ValueError:
        return
    if not isinstance(found, dict) or not any(name in found for name in names):
        return
    kept = {name: value for name, value in found.items() if name not in names}
    if kept:
        environ[MANAGED_ENV] = json.dumps(kept, sort_keys=True)
    else:
        environ.pop(MANAGED_ENV, None)


def _local_cache_module() -> ModuleType | None:
    """``tensorrt_llm._local_cache``, also when this file runs as a script, or None without it.

    That module also uses only the standard library.
    """
    if __package__:
        return importlib.import_module(f"{__package__}._local_cache")
    name = "_trtllm_kernel_cache_local_cache"
    module = sys.modules.get(name)
    if module is None:
        path = Path(__file__).with_name("_local_cache.py")
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            return None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except OSError:
            del sys.modules[name]
            return None
    return module


@dataclasses.dataclass(frozen=True)
class CacheDir:
    """The directory of a cache in the processes of an environment (:meth:`CacheLayout.dir`).

    Attributes:
        cache: The cache.
        path: The directory, or None when the processes pick it: a directory ``worker-<N>`` of
            ``TRTLLM_LOCAL_CACHE_DIR``, or the default directory of the library.
        owner: What gives the directory, from :data:`USER` to :data:`DEFAULT` (:class:`CacheLayout`).
        kernel_cache: The directory of the cache in the kernel cache directory, or None when the
            kernel cache directory does not hold the cache.
    """

    cache: Cache
    path: str | None
    owner: str
    kernel_cache: Path | None

    @property
    def loadable(self) -> bool:
        """Whether the processes use the directory of the cache in the kernel cache directory.

        ``load`` then fills the directory that the processes use, and ``store`` reads it.
        """
        return (
            self.kernel_cache is not None
            and self.path is not None
            and _is_in_dir(Path(self.path), self.kernel_cache)
        )

    @property
    def where(self) -> str:
        """The directory and its owner, or what picks the directory, for a message."""
        if self.path is not None:
            return f"{self.path} ({self.owner})"
        if self.owner == LOCAL:
            return f"a directory of {LOCAL_CACHE_DIR_ENV}"
        return "the default directory of the library"


class CacheLayout:
    """The directory of each cache of :data:`CACHES` in the processes of an environment.

    A cache uses the first of these directories that applies:

    1. The value of its variable, when TensorRT-LLM did not set it (:data:`USER`).
    2. Its directory in the kernel cache directory, ``$TRTLLM_KERNEL_CACHE_DIR``
       (:data:`KERNEL_CACHE`, :func:`cache_dirs`).
    3. A directory ``worker-<N>`` of ``TRTLLM_LOCAL_CACHE_DIR`` (:data:`LOCAL`,
       :attr:`Cache.local`).
    4. The directory of a ``TLLM_JIT_SHARE_DIR`` that the user set (:data:`SHARE`,
       :attr:`Cache.share`).
    5. Its path in ``TRTLLM_CACHE_DIR`` (:data:`UNIFIED`, :data:`UNIFIED_PATHS`).
    6. The default directory of the library (:data:`DEFAULT`).

    TensorRT-LLM gives the values of the steps 2 to 5 in this process or in a parent process.
    :data:`MANAGED_ENV` lists those of step 2 (:func:`managed`). A value of step 2 to 5 yields to
    the kernel cache directory of the process, as the steps 3 to 5 keep a value that is set. A
    value that the overrides of an MPI pool gave is of step 1, also when it is equal to a value of
    the steps 2 to 5 (:func:`disown`). A FlashInfer workspace ``rank-<n>`` that
    ``trtllm-llmapi-launch`` or an MPI pool locked for the process stays (:data:`SLOT`). An empty
    value counts as unset.

    :func:`configure`, ``load``, ``store``, MPI pools and ``trtllm-llmapi-launch`` use this class.
    ``load`` thus fills the directories that the processes use, and ``store`` reads them.

    Args:
        environ: The environment of the processes.
        package_dir: The ``tensorrt_llm`` package whose RECORD names the directories of the caches
            with :attr:`Cache.sources` (:func:`source_digests`).
        kernel_root: The kernel cache directory of the processes; ``$TRTLLM_KERNEL_CACHE_DIR`` by
            default.
        digests: The :func:`source_digests` to use instead of those of ``package_dir``.
        nvcc: The :func:`nvcc_digest` to use instead of the one of ``environ``.
    """

    def __init__(
        self,
        environ: Mapping[str, str],
        package_dir: Path | None = None,
        kernel_root: Path | str | None = None,
        digests: Mapping[str, str] | None = None,
        nvcc: str | None = None,
    ) -> None:
        self.environ = environ
        root = environ.get(KERNEL_CACHE_DIR_ENV) if kernel_root is None else str(kernel_root)
        self.kernel_root = Path(os.path.expanduser(root)) if root else None
        self._package_dir = package_dir
        self._digests = digests
        self._nvcc = nvcc
        self._managed = managed(environ)
        self._explicit = explicit_values(environ)

    def _value(self, name: str) -> str | None:
        return self.environ.get(name) or None

    def _local_base(self) -> str | None:
        """``TRTLLM_LOCAL_CACHE_DIR`` as ``_local_cache`` reads it."""
        return (self.environ.get(LOCAL_CACHE_DIR_ENV) or "").strip() or None

    def _kernel_cache_dir(self, cache: Cache) -> Path | None:
        """The directory of ``cache`` in the kernel cache directory, or None when none applies.

        None applies without a kernel cache directory, when a variable of the cache's
        :attr:`Cache.unkeyed_env` is set, or when its sources have no digest.
        """
        if self.kernel_root is None or any(name in self.environ for name in cache.unkeyed_env):
            return None
        if cache.sources:
            if self._digests is None:
                self._digests = source_digests(self._package_dir)
            if self._nvcc is None:
                self._nvcc = nvcc_digest(self.environ)
        return _cache_dir(self.kernel_root, cache, self._digests or {}, self._nvcc or "none")

    def _is_local_dir(self, cache: Cache, value: str) -> bool:
        """Whether ``value`` is the directory of ``cache`` in a ``worker-<N>`` of ``_local_cache``."""
        base = self._local_base()
        if not cache.local or base is None:
            return False
        local_cache = _local_cache_module()
        if local_cache is None:
            return False
        environ = {LOCAL_CACHE_DIR_ENV: base, cache.env: value}
        local_cache.strip_managed_env(environ)
        return cache.env not in environ

    def _share_dir(self, cache: Cache) -> str | None:
        share = self._value(SHARE_DIR_ENV)
        if not cache.share or share is None or self.environ.get(SHARE_DEFAULT_ENV) == "1":
            return None
        return os.path.join(share, cache.subdir)

    def _unified_path(self, name: str) -> str | None:
        root = self._value(UNIFIED_CACHE_DIR_ENV)
        return None if root is None else unified_paths(root).get(name)

    def owner(self, name: str, value: str) -> str:
        """What gave ``value`` to the variable ``name`` of a cache: :data:`USER` to :data:`UNIFIED`."""
        cache = _CACHE_BY_ENV[name]
        if self._explicit.get(name) == value:
            return USER
        if self._managed.get(name) == value:
            return KERNEL_CACHE
        if name == FLASHINFER_ENV and self.environ.get(FLASHINFER_SLOT_ENV) == "1":
            return SLOT
        if self._is_local_dir(cache, value):
            return LOCAL
        if value == self._share_dir(cache):
            return SHARE
        if value == self._unified_path(name):
            return UNIFIED
        return USER

    def dir(self, name: str) -> CacheDir:
        """The directory that the processes use for the cache of the variable ``name``."""
        cache = _CACHE_BY_ENV[name]
        target = self._kernel_cache_dir(cache)
        value = self._value(name)
        if value is not None:
            owner = self.owner(name, value)
            if owner in (USER, SLOT):
                return CacheDir(cache, value, owner, target)
            if target is not None:
                return CacheDir(cache, str(target), KERNEL_CACHE, target)
            # apply() removes a value of step 2 when no directory of the kernel cache directory
            # applies.
            if owner != KERNEL_CACHE or self.kernel_root is None:
                return CacheDir(cache, value, owner, target)
        elif target is not None:
            return CacheDir(cache, str(target), KERNEL_CACHE, target)
        if cache.local and self._local_base() is not None:
            return CacheDir(cache, None, LOCAL, target)
        share = self._share_dir(cache)
        if share is not None:
            return CacheDir(cache, share, SHARE, target)
        unified = self._unified_path(name)
        if unified is not None:
            return CacheDir(cache, unified, UNIFIED, target)
        return CacheDir(cache, None, DEFAULT, target)

    def apply(self) -> dict[str, str]:
        """Point the caches of :data:`CACHES` into the kernel cache directory, as :meth:`dir` gives.

        ``environ`` must be mutable. The variables of step 2 that no directory of the kernel cache
        directory replaces are removed. A cache whose :attr:`Cache.create` directory cannot be
        made keeps its other directory. :data:`MANAGED_ENV` then lists the variables that this
        sets. Without a kernel cache directory, nothing changes.

        Returns:
            The variables that were set, with their values.
        """
        if self.kernel_root is None:
            return {}
        environ = self.environ
        if not isinstance(environ, MutableMapping):
            raise TypeError("CacheLayout.apply() needs a mutable environment")
        changed = {}
        for cache in CACHES:
            directory = self.dir(cache.env)
            if cache.env in self._managed:
                del environ[cache.env]
            if directory.owner != KERNEL_CACHE:
                continue
            if cache.create:
                try:
                    Path(directory.path).mkdir(parents=True, exist_ok=True)
                except OSError as error:
                    log(f"not setting {cache.env}: {error}")
                    continue
            environ[cache.env] = changed[cache.env] = directory.path
        if changed:
            environ[MANAGED_ENV] = json.dumps(changed, sort_keys=True)
        else:
            environ.pop(MANAGED_ENV, None)
        return changed

    def flashinfer_workspaces(
        self, explicit: bool = False, default_root: str = FLASHINFER_SLOT_ROOT
    ) -> tuple[str, str | None]:
        """How the ranks of ``trtllm-llmapi-launch``, or an MPI pool's workers, get a workspace.

        The processes keep a FlashInfer workspace of :data:`USER`. Each process otherwise locks a
        workspace ``rank-<n>`` in a root: the FlashInfer directory of the kernel cache directory, a
        workspace of step 2 without it, the one of ``TRTLLM_CACHE_DIR``, or else ``default_root``.
        With ``TRTLLM_FLASHINFER_WORKSPACE_PER_PROCESS=0``, the processes share one workspace
        instead: the one that the kernel cache of each process gives, or the one that they get.

        Args:
            explicit: The caller gives the workspace, as the overrides of an MPI pool can.
            default_root: The root when no other one applies.

        Returns:
            ``("keep", None)`` when the processes keep the workspace of the environment, or none;
            ``("unset", None)`` when the kernel cache of each process sets the workspace;
            ``("share", <path>)`` when the processes share the workspace ``<path>``;
            ``("slots", <root>)`` when each process locks a workspace ``<root>/rank-<n>``.
        """
        value = self._value(FLASHINFER_ENV)
        if explicit or (value is not None and self.owner(FLASHINFER_ENV, value) == USER):
            return "keep", None
        target = self._kernel_cache_dir(_CACHE_BY_ENV[FLASHINFER_ENV])
        unified = self._unified_path(FLASHINFER_ENV)
        if self.environ.get(FLASHINFER_PER_PROCESS_ENV, "1") == "0":
            if target is not None:
                return "unset", None
            if value is None and unified is not None:
                return "share", unified
            return "keep", None
        if target is not None:
            return "slots", str(target)
        if value is not None and self._managed.get(FLASHINFER_ENV) == value:
            return "slots", value
        return "slots", unified or default_root


def configure(
    environ: MutableMapping[str, str] | None = None,
    package_dir: Path | None = None,
) -> dict[str, str]:
    """Point the caches of :data:`CACHES` into ``$TRTLLM_KERNEL_CACHE_DIR`` (:meth:`CacheLayout.apply`).

    Args:
        environ: The environment to update; ``os.environ`` by default.
        package_dir: The ``tensorrt_llm`` package whose RECORD names the directories of the caches
            with :attr:`Cache.sources`.

    Returns:
        The variables that were set, with their values.
    """
    environ = os.environ if environ is None else environ
    return CacheLayout(environ, package_dir).apply()


def _cache_dir(root: Path, cache: Cache, digests: Mapping[str, str], nvcc: str) -> Path | None:
    """Directory of ``cache`` under ``root``, or None when its sources have no digest.

    ``nvcc`` is the :func:`nvcc_digest` of the processes that use the directory
    (:attr:`Cache.sources`).
    """
    path = root / cache.subdir
    if not cache.sources:
        return path
    if cache.env not in digests:
        return None
    name = digests[cache.env]
    if "nvcc" in cache.pool_key and nvcc != "none":
        name = f"{name}-nvcc-{nvcc}"
    return path / name


def cache_dirs(root: Path, digests: Mapping[str, str], nvcc: str) -> dict[str, Path]:
    """Directory of each cache of :data:`CACHES` under ``root``, by variable name.

    A cache whose sources have no digest in ``digests`` is left out. ``nvcc`` is the
    :func:`nvcc_digest` of the processes that use the directories.
    """
    dirs = {}
    for cache in CACHES:
        path = _cache_dir(root, cache, digests, nvcc)
        if path is not None:
            dirs[cache.env] = path
    return dirs


def safe_name(name: str, shorten: bool = False) -> str:
    """``name`` as one path component: characters other than ``[A-Za-z0-9._-]`` become ``_``.

    Args:
        shorten: Give a name of more than 200 characters its first 183 characters and a digest of
            the full name, instead of raising.
    """
    name = re.sub(r"[^A-Za-z0-9._-]", "_", name).lstrip("._-")
    if shorten and len(name) > 200:
        name = f"{name[:183]}-{hashlib.sha256(name.encode()).hexdigest()[:16]}"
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
            with open(Path(CUDA_TOOLKIT, "version.json"), encoding="utf-8") as f:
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


def _files_digest(rows: Iterable[tuple[str, str]]) -> str:
    """A digest of ``(path in RECORD, recorded hash)`` rows, or ``"none"`` without rows."""
    ordered = sorted(rows)
    if not ordered:
        return "none"
    digest = hashlib.sha256()
    for recorded_name, recorded in ordered:
        digest.update(f"{recorded_name}\0{recorded}\n".encode())
    return digest.hexdigest()[:16]


def _distribution_files(name: str) -> str:
    """A digest of the files that the RECORD of distribution ``name`` lists with a hash.

    The digest is ``"none"`` when the distribution is not installed or has no RECORD.
    """
    try:
        text = importlib.metadata.distribution(name).read_text("RECORD") or ""
    except (importlib.metadata.PackageNotFoundError, OSError, ValueError):
        return "none"
    return _files_digest(
        (row[0], row[1])
        for row in csv.reader(text.splitlines())
        if len(row) >= 2 and row[1].startswith("sha256=")
    )


def _check_owned(path: Path, info: os.stat_result | None = None) -> os.stat_result:
    """Raise unless ``path`` is a directory or file of this user that others cannot change."""
    info = info or os.lstat(path)
    if not (stat.S_ISDIR(info.st_mode) or stat.S_ISREG(info.st_mode)):
        raise StoreError(f"{path} is neither a directory nor a regular file")
    if info.st_uid != os.getuid() or info.st_mode & 0o022:
        raise StoreError(f"{path} is not owned by this user or is writable by others")
    return info


def check_store(store: Path) -> None:
    """Raise unless ``store`` is a directory of this user or root that not all users can write to.

    Its group can write to it, as to a project directory. Loads and stores refuse each directory
    and file below it that another user owns or that others can write to (:func:`_check_owned`).
    """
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


def _copy_file(
    src: Path, dst: Path, root: str, entry: list, deadline: float, latest_ns: int
) -> None:
    """Copy an entry's file, checking its size, owner and sha256, with its mtime and mode.

    ``root`` is the real path of the directory of objects, which ``src`` must not leave. The copy
    gets the mtime of the entry, but not one after ``latest_ns``: the clock of the node that built
    the file can be ahead (:func:`_file_usage`).

    Raises:
        BadObject: ``src`` is missing, or its size or sha256 does not match the entry.
    """
    size, sha256, mtime_ns, mode = entry
    if time.monotonic() > deadline:
        raise TimeoutError("ran out of time")
    if not os.path.realpath(src).startswith(root + os.sep):
        raise StoreError(f"{src} leaves {root}")
    try:
        info = _check_owned(src)
    except FileNotFoundError as error:
        raise BadObject(f"{src} is missing") from error
    if not stat.S_ISREG(info.st_mode) or info.st_size != size:
        raise BadObject(f"{src} does not match its entry")
    digest = hashlib.sha256()
    with open(src, "rb") as fin, open(dst, "xb") as fout:
        while chunk := fin.read(_CHUNK):
            digest.update(chunk)
            fout.write(chunk)
            if time.monotonic() > deadline:
                raise TimeoutError("ran out of time")
    if digest.hexdigest() != sha256:
        raise BadObject(f"{src} does not match its sha256")
    os.chmod(dst, (int(mode) & 0o755) | 0o600)
    mtime_ns = min(int(mtime_ns), latest_ns)
    os.utime(dst, ns=(mtime_ns, mtime_ns))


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


def _read_marker(directory: Path, strict: bool = False) -> dict | None:
    """The marker of a kernel cache directory that ``load`` made, or None.

    The marker must be a regular file, not a link, that records the time of the load.

    Args:
        strict: Raise when the marker is there but cannot be read or is not valid, instead of
            returning None, which stands for a directory that ``load`` did not make.
    """
    path = directory / MARKER
    try:
        # One open checks and reads the same file: a link fails to open, and a FIFO opens at once.
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        return None
    except OSError:
        if strict:
            raise
        return None
    try:
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise ValueError("it is not a regular file")
            chunks = []
            while chunk := os.read(fd, _CHUNK):
                chunks.append(chunk)
        finally:
            os.close(fd)
        marker = json.loads(b"".join(chunks).decode("utf-8"))
        if not isinstance(marker, dict) or not isinstance(marker.get("loaded_at_ns"), int):
            raise ValueError("it records no time of a load")
    except OSError:
        if strict:
            raise
        return None
    except ValueError as error:
        if strict:
            raise StoreError(f"{path} is not a marker of load: {error}") from error
        return None
    return marker


def _remove_cache_dir(path: Path) -> None:
    """Remove a kernel cache directory that ``load`` made, or an empty one; raise for others."""
    if not os.path.lexists(path):
        return
    if not path.is_symlink() and path.is_dir():
        if _read_marker(path) is not None:
            shutil.rmtree(path)
            return
        if not any(path.iterdir()):
            path.rmdir()
            return
    raise StoreError(f"{path} exists and was not made by load")


def _make_cache_dir(path: Path, info: dict) -> dict:
    """Make a kernel cache directory that a later ``load`` may replace.

    Its marker records ``info`` and when it was made, which :func:`usage` takes as the time of the
    load: the files that a load copies keep the older mtimes of their builds. Its list of copied
    units (:data:`COPIED_UNITS`) is empty.

    Returns:
        The marker.
    """
    path.mkdir(mode=0o755)
    marker = {**info, "loaded_at_ns": time.time_ns()}
    (path / MARKER).write_text(json.dumps(marker), encoding="utf-8")
    (path / COPIED_UNITS).write_text("{}", encoding="utf-8")
    return marker


def _unit_digest(files: dict[str, str]) -> str:
    """A digest of the contents of a unit, from the sha256 of each of its files by path."""
    digest = hashlib.sha256()
    for name in sorted(files):
        digest.update(f"{name}\0{files[name]}\0".encode())
    return digest.hexdigest()


def _copied_units(directory: Path) -> dict[str, dict[str, str]]:
    """The digest of each unit that ``load`` copied to ``directory``, by type name and unit.

    Raises:
        OSError: The list cannot be read.
        StoreError: The list is not valid.
    """
    path = directory / COPIED_UNITS
    try:
        found = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as error:
        raise StoreError(f"{path} is not a list of copied units: {error}") from error
    if not isinstance(found, dict) or not all(
        isinstance(units, dict)
        and all(isinstance(digest, str) and _SHA256.fullmatch(digest) for digest in units.values())
        for units in found.values()
    ):
        raise StoreError(f"{path} is not a list of copied units")
    return found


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
    record. :func:`expire_old_builds` lets ninja rebuild the builds that are older than the install.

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


@dataclasses.dataclass(frozen=True)
class _InstallState:
    """The install of a distribution, as :func:`_install_state` reads it.

    Attributes:
        installed: The mtime of its RECORD, which the install writes.
        settled: Whether :func:`settle_ninja_sources` settled its files.
        files: ``(path in RECORD, recorded hash)`` of each file that its RECORD lists with a hash.
    """

    installed: int
    settled: bool
    files: tuple[tuple[str, str], ...]


def _install_state(name: str) -> _InstallState | None:
    """The install of distribution ``name``, or None when its RECORD cannot be read.

    Some of the files that the RECORD lists with a hash are checked for :data:`SOURCE_MTIME`, which
    :func:`settle_ninja_sources` gives them all.
    """
    try:
        distribution = importlib.metadata.distribution(name)
        text = distribution.read_text("RECORD") or ""
    except (importlib.metadata.PackageNotFoundError, OSError, ValueError):
        return None
    record = None
    files = []
    hashed = []
    for row in csv.reader(text.splitlines()):
        if not row:
            continue
        if row[0].endswith(".dist-info/RECORD"):
            record = row[0]
        elif len(row) >= 2 and row[1].startswith("sha256="):
            files.append((row[0], row[1]))
            if not row[0].endswith((".py", ".pyc")):
                hashed.append(row[0])
    if record is None:
        return None
    settled = False
    try:
        installed = os.stat(distribution.locate_file(record)).st_mtime_ns
        for path in hashed[:: max(1, len(hashed) // _SETTLED_SAMPLE)]:
            try:
                info = os.lstat(distribution.locate_file(path))
            except FileNotFoundError:
                continue
            if stat.S_ISREG(info.st_mode) and info.st_mtime_ns == SOURCE_MTIME * 10**9:
                settled = True
                break
    except OSError:
        return None
    return _InstallState(installed, settled, tuple(files))


def expire_old_builds(environ: Mapping[str, str] | None = None) -> int:
    """Let ninja rebuild the FlashInfer builds in the workspace that are older than the install.

    Ninja does not rebuild an output that is newer than its sources. A file that
    :func:`settle_ninja_sources` settled is older than each output, so an output that was built
    before the install, maybe from other contents of the file, is then current too. When the
    installed files are settled, this function gives each object (``*.o``) and library (``*.so``) of
    the FlashInfer workspace of ``environ`` that is older than the RECORD of a distribution of
    :attr:`Cache.ninja_sources` an mtime before :data:`SOURCE_MTIME`. Ninja then rebuilds it, as it
    does without settled files; other workspaces and the installed files do not change. The
    workspace is ``$FLASHINFER_WORKSPACE_BASE``, or the home directory without it. The nearest
    directory with a :data:`MARKER`, the workspace or a parent, decides whether the workspace keeps
    its builds. It keeps them when a load made that directory after the install, for the same
    installed files (:data:`MARKER_SOURCES`). They are then the load's copies, or builds after it.

    Returns:
        How many builds got the older mtime.
    """
    environ = os.environ if environ is None else environ
    base = Path(
        os.path.abspath(os.path.expanduser(environ.get("FLASHINFER_WORKSPACE_BASE") or "~"))
    )
    builds = base / ".cache" / "flashinfer"
    if not os.path.isdir(builds):
        return 0
    states = {name: _install_state(name) for name in _NINJA_SOURCES}
    found = [state for state in states.values() if state is not None]
    if not any(state.settled for state in found):
        return 0
    installed = max(state.installed for state in found)
    for directory in (base, *base.parents):
        try:
            if not _exists(directory / MARKER):
                continue
        except OSError:
            continue
        marker = _read_marker(directory)
        if marker is not None and marker["loaded_at_ns"] >= installed:
            sources = {
                name: "none" if state is None else _files_digest(state.files)
                for name, state in states.items()
            }
            if marker.get(MARKER_SOURCES) == sources:
                return 0
        break
    settled_ns = SOURCE_MTIME * 10**9
    expired = 0
    failed = []
    for parent, _, files in os.walk(builds):
        for name in files:
            if not name.endswith((".o", ".so")):
                continue
            path = os.path.join(parent, name)
            try:
                info = os.lstat(path)
                if stat.S_ISREG(info.st_mode) and settled_ns <= info.st_mtime_ns < installed:
                    os.utime(path, ns=(info.st_atime_ns, settled_ns - 10**9))
                    expired += 1
            except OSError as error:
                failed.append(f"{path}: {error}")
    if failed:
        log(f"kept the mtime of {len(failed)} old FlashInfer builds, such as {failed[0]}")
    if expired:
        log(
            f"gave {expired} FlashInfer builds in {base} an mtime before the settled sources: they "
            "are older than the install"
        )
    return expired


def _skipped(relative: PurePosixPath, cache: Cache) -> bool:
    """Whether the store leaves out a path of ``cache``: excluded, a lock or a temporary file.

    A file named ``lock`` is the lock of a build of ``torch.utils.cpp_extension``, which makes the
    later builds in its directory wait until it goes. PyTorch writes a kernel of its NVRTC cache
    to ``<name>_tmp_<pid>`` first.
    """
    if any(
        relative.parts[: len(PurePosixPath(e).parts)] == PurePosixPath(e).parts
        for e in cache.exclude
    ):
        return True
    name = relative.name
    return (
        name == "lock"
        or name.endswith((".lock", ".tmp", ".partial"))
        or name.startswith(".tmp")
        or re.search(r"_tmp_[0-9]+$", name) is not None
        or any(part.startswith("tmp.pid_") for part in relative.parts)
    )


def _tree_files(top: Path) -> list[Path]:
    """The regular files in the directory ``top`` and in its directories, not through symlinks.

    Unlike :func:`os.walk`, the search does not skip a directory that it cannot list.

    Raises:
        OSError: A directory cannot be listed, or the type of an entry in it cannot be read.
    """
    files = []
    pending = [top]
    while pending:
        with os.scandir(pending.pop()) as entries:
            for entry in entries:
                mode = entry.stat(follow_symlinks=False).st_mode
                if stat.S_ISDIR(mode):
                    pending.append(Path(entry.path))
                elif stat.S_ISREG(mode):
                    files.append(Path(entry.path))
    return files


def _cache_files(path: Path, cache: Cache) -> list[tuple[PurePosixPath, Path]]:
    """The files of ``cache`` in its directory ``path`` that a store keeps, by path in ``path``.

    Raises:
        OSError: A directory in ``path`` cannot be listed, or the type of an entry cannot be read.
    """
    try:
        if not stat.S_ISDIR(os.lstat(path).st_mode):
            return []
    except FileNotFoundError:
        return []
    files = []
    for file in _tree_files(path):
        relative = PurePosixPath(file.relative_to(path).as_posix())
        if not _skipped(relative, cache):
            files.append((relative, file))
    return files


def unit_key(cache: Cache, relative: PurePosixPath) -> str:
    """The unit of the file at ``relative`` in the directory of ``cache``.

    A unit is what one build makes and a load copies whole, from the job that added it: the
    directory of a Triton kernel or of a DeepGEMM kernel, a FlashInfer module's build and generated
    sources in one workspace (the build records the workspace's path), the files of a directory of
    a cache with :attr:`Cache.build_dirs`, or else the file. The key of a directory ends with
    ``/``.
    """
    parts = relative.parts
    if cache.build_dirs and len(parts) > 1:
        return "/".join(parts[:-1]) + "/"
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


def _cache_units(path: Path, cache: Cache) -> dict[str, dict[str, Path]]:
    """The files of ``cache`` in its directory ``path`` that the store keeps, by unit and path.

    Raises:
        OSError: A directory in ``path`` cannot be listed, or the type of an entry cannot be read.
    """
    units: dict[str, dict[str, Path]] = {}
    for relative, file in _cache_files(path, cache):
        if relative.name not in cache.node_files:
            units.setdefault(unit_key(cache, relative), {})[relative.as_posix()] = file
    if cache.build_dirs:
        for unit in [unit for unit, files in units.items() if not _ninja_finished(files)]:
            log(f"{cache.subdir}: leaving out {unit}: cannot tell that ninja finished it")
            del units[unit]
    return units


#: The longest time from the end of a command that the ``.ninja_log`` of Ninja 1.12 or later gives
#: to the mtime of its output. It covers a tick of the clock of the file system and the rounding of
#: the log.
_NINJA_SLACK_NS = 20_000_000


def _build_outputs(line: str) -> list[str] | None:
    """The outputs of a ``build`` line of ``build.ninja``, or None when the check cannot read them.

    The outputs come before the first ``:`` that ``$`` does not escape. A ``$`` before a character
    other than a space, ``:`` or ``$`` starts a variable, or continues the statement on the next
    line.
    """
    outputs, output = [], ""
    characters = iter(line[len("build ") :])
    for character in characters:
        if character == "$":
            character = next(characters, "")
            if character not in (" ", ":", "$"):
                return None
            output += character
        elif character in (" ", "|", ":"):
            if output:
                outputs.append(output)
            output = ""
            if character == ":":
                return outputs
        else:
            output += character
    return None


def _ninja_finished(files: Mapping[str, Path]) -> bool:
    """Whether ninja finished each output of a unit's ``build.ninja`` that exists.

    When a command ends well, ninja adds a record of each of its outputs to the ``.ninja_log``
    beside ``build.ninja``. The latest record of an output can be of an earlier build of it, so
    each output must agree with its record. Ninja 1.11 (log version 5) records the mtime of the
    output, which must not change. Ninja 1.12 and later (versions 6 and 7) record the start of the
    command, and the output must have an mtime from that start to the end of the command
    (:data:`_NINJA_SLACK_NS`). No
    output can be newer than the log. Ninja 1.12 and later write ``.ninja_lock`` when a command
    starts, and remove it when they stop, also on an interrupt. A lock thus shows a ninja that was
    killed, and the unit fails. A unit without a ``build.ninja`` passes. A unit also fails when the
    check cannot read all of its outputs: an output outside its directory or with a variable, or a
    ``builddir``, ``include`` or ``subninja`` statement.

    Args:
        files: The files of a unit of a cache with :attr:`Cache.build_dirs`, by path in the
            cache's directory.
    """
    manifest = next((file for name, file in files.items() if name.endswith("/build.ninja")), None)
    if manifest is None:
        return True
    if os.path.lexists(manifest.parent / ".ninja_lock"):
        return False
    directory = os.path.realpath(manifest.parent)
    log_path = manifest.parent / ".ninja_log"
    try:
        text = manifest.read_text(encoding="utf-8", errors="replace")
        logged = log_path.read_text(encoding="utf-8", errors="replace")
        logged_ns = os.stat(log_path).st_mtime_ns
    except OSError:
        return False
    if re.search(r"^(builddir *=|include |subninja )", text, flags=re.MULTILINE):
        return False
    lines = logged.splitlines()
    header = re.fullmatch(r"# ninja log v([0-9]+)", lines[0]) if lines else None
    if header is None or int(header[1]) < 5:
        return False
    version = int(header[1])
    records = {}
    for line in lines[1:]:
        fields = line.split("\t")
        if len(fields) < 5:
            continue
        try:
            record = tuple(int(field) for field in fields[:3])
        except ValueError:
            return False
        # A later record of an output replaces an earlier one, as in ninja.
        records[os.path.realpath(os.path.join(directory, fields[3]))] = record
    for line in text.splitlines():
        if not line.startswith("build "):
            continue
        outputs = _build_outputs(line)
        if outputs is None:
            return False
        for output in outputs:
            path = os.path.realpath(os.path.join(directory, output))
            if os.path.commonpath([path, directory]) != directory:
                return False
            try:
                mtime_ns = os.stat(path).st_mtime_ns
            except FileNotFoundError:
                continue
            except OSError:
                return False
            if path not in records or mtime_ns > logged_ns:
                return False
            start_ms, end_ms, recorded_ns = records[path]
            if version == 5:
                finished = mtime_ns == recorded_ns
            else:
                duration_ns = (end_ms - start_ms + 1) * 1_000_000 + _NINJA_SLACK_NS
                finished = recorded_ns <= mtime_ns <= recorded_ns + duration_ns
            if not finished:
                return False
    return True


def node_versions() -> dict[str, str] | None:
    """What the type keys of this node name, or None when it cannot tell.

    The GPU architecture and driver, the CUDA version, the Python ABI, the versions of
    :data:`VERSIONED_DISTRIBUTIONS`, the files of each distribution that a type key names by its
    files as ``<distribution>-files`` (:attr:`Cache.ninja_sources`, :attr:`Cache.pool_key`), and
    the NVCC variables and the toolkit of NVCC of this process (:func:`nvcc_digest`) as ``nvcc``.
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
        **{f"{name}-files": _distribution_files(name) for name in _FILES_KEYED},
        "nvcc": nvcc_digest(os.environ),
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


def _type_name(unit_type: UnitType) -> str:
    """The path of ``unit_type`` in the pool, ``<architecture>-<ABI>/<subdir>/<digest>``."""
    return "/".join(unit_type.path.parts[-3:])


def unit_types(
    store: Path, versions: Mapping[str, str], digests: Mapping[str, str]
) -> dict[str, UnitType]:
    """The type of each cache's units on a node with ``versions``, by variable.

    A cache whose sources have no digest in ``digests`` has none.
    """
    root = store / LAYOUT / safe_name(f"{versions['architecture']}-{versions['abi']}")
    types = {}
    for cache in CACHES:
        key = {name: versions[name] for name in cache.pool_key}
        for name in cache.ninja_sources:
            key[f"{name}-files"] = versions[f"{name}-files"]
        if cache.sources:
            if cache.env not in digests:
                continue
            key["source"] = digests[cache.env]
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


def _exists(path: Path) -> bool:
    """Whether ``path`` exists; raises the errors other than a missing file."""
    try:
        os.lstat(path)
    except FileNotFoundError:
        return False
    return True


def _is_in_dir(path: Path, directory: Path) -> bool:
    """Whether ``path`` is ``directory`` or a path in it, with ``~`` expanded."""
    path, directory = (Path(os.path.abspath(os.path.expanduser(p))) for p in (path, directory))
    return path == directory or directory in path.parents


def read_record(path: Path, cache: Cache, strict: bool = False) -> Record | None:
    """The record at ``path``, or None when it is gone, foreign or invalid.

    Each file of a unit must belong to the unit by :func:`unit_key`. A record whose quarantine
    cannot be checked is skipped too.

    Args:
        strict: Raise the errors other than a missing file, instead of skipping the record, so
            that a prune never takes a record that it could not read for one that names nothing.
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
            and all(isinstance(unit, str) for unit in data["used"])
        ):
            raise StoreError(f"{path} is not a record of units")
        for unit, files in data["units"].items():
            if not isinstance(files, dict) or not files:
                raise StoreError(f"unit {unit!r} has no files")
            for name, entry in files.items():
                if unit_key(cache, _relative(name)) != unit or not _valid_entry(entry):
                    raise StoreError(f"{name!r} is not a file of unit {unit!r}")
        quarantined = _exists(path.parent.parent / QUARANTINE_DIR / path.name)
    except FileNotFoundError:
        return None
    except OSError as error:
        if strict:
            raise
        log(f"skipping {path}: {error}")
        return None
    except (ValueError, StoreError) as error:
        log(f"skipping {path}: {error}")
        return None
    return Record(path, data, quarantined)


def list_records(unit_type: UnitType, strict: bool = False) -> list[Record]:
    """The records of ``unit_type``, oldest first, quarantined ones included.

    Args:
        strict: Raise the errors that listing or reading the records gives (:func:`read_record`).
    """
    directory = unit_type.path / UNITS
    try:
        paths = _entries(directory)
    except OSError as error:
        if strict:
            raise
        log(f"skipping the records of {directory}: {error}")
        return []
    records = []
    for path in paths:
        if path.name.startswith(".") or path.suffix != ".json":
            continue
        record = read_record(path, unit_type.cache, strict)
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


def _load_unit(
    objects: str, base: Path, files: dict[str, list], deadline: float, latest_ns: int
) -> tuple[str, str | None] | None:
    """Copy one unit's files from the directory ``objects`` to ``base`` (:func:`_copy_file`).

    Returns:
        None, or why the unit was not copied, with the sha256 of the object that was missing or
        damaged, if one was. The unit's copied files are then removed.
    """
    copied = []
    sha256 = None
    try:
        for name, entry in files.items():
            sha256 = entry[1]
            dst = base / _relative(name)
            copied.append(dst)
            _copy_file(Path(objects, sha256[:2], sha256), dst, objects, entry, deadline, latest_ns)
    except (OSError, StoreError, TimeoutError) as error:
        for path in copied:
            path.unlink(missing_ok=True)
        return str(error) or type(error).__name__, sha256 if isinstance(error, BadObject) else None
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
    """Copy every unit of the pool's types for this node to ``dest``, making its missing parents.

    A unit that cannot be copied whole is left out, as are the units still to copy when the
    timeout passes; the load is cold when it copies none. After a load that copied ninja builds,
    :func:`settle_ninja_sources` lets ninja take them as current. A type is not loaded when its
    processes use a directory outside ``dest`` (:attr:`CacheDir.loadable`). Settled sources could
    then also hide a change from the ninja builds of that directory.

    The marker of ``dest`` lists, by type, the objects that were missing or damaged
    (``bad_objects``), which :func:`publish_units` writes again or removes. After a load that
    copied units, it also gives the installed files that the ninja builds are for
    (:data:`MARKER_SOURCES`). :data:`COPIED_UNITS` in ``dest`` lists the digest of each unit that
    the load copied.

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
        dest.parent.mkdir(parents=True, exist_ok=True)
        _remove_cache_dir(dest)
    except (OSError, StoreError) as error:
        log(f"using no caches: {error}")
        return "cold", summary
    partial = dest.with_name(f"{dest.name}.partial-{os.getpid()}")
    # By type: the objects that were missing or damaged.
    bad: dict[str, set[str]] = {}
    ninja_loaded = False
    try:
        versions = node_versions()
        if versions is None:
            raise StoreError("cannot tell which units this node can use")
        digests = source_digests()
        dirs = cache_dirs(partial, digests, versions["nvcc"])
        layout = CacheLayout(os.environ, kernel_root=dest, digests=digests, nvcc=versions["nvcc"])
        # Per unit: the type's objects directory, the cache directory, the unit's files, the
        # type's name in the store and the unit.
        plan: list[tuple[str, Path, dict[str, list], str, str]] = []
        records = 0
        adders = []
        ninja_labels = set()
        for name, unit_type in unit_types(store, versions, digests).items():
            directory = layout.dir(name)
            if not directory.loadable:
                log(f"not loading {unit_type.cache.subdir}: the processes use {directory.where}")
                continue
            if unit_type.cache.ninja_sources:
                ninja_labels.add(_type_name(unit_type))
            check_pool(store, unit_type)
            found = list_records(unit_type)
            records += len(found)
            adders += [record for record in found if record.units and not record.quarantined]
            objects = os.path.realpath(unit_type.path / OBJECTS)
            label = _type_name(unit_type)
            plan += [
                (objects, dirs[name], files, label, unit)
                for unit, files in pool_units(found).items()
            ]
        if not plan:
            raise StoreError("the pool has no units for this node")
        newest = max(adders, key=lambda record: (record.data["published_at"], record.path.name))
        total = sum(entry[0] for _, _, files, _, _ in plan for entry in files.values())
        free = shutil.disk_usage(dest.parent).free
        if free < total + reserve_bytes:
            raise StoreError(f"{free} bytes free for units of {total} bytes")
        sources = {name: versions[f"{name}-files"] for name in _NINJA_SOURCES}
        marker = _make_cache_dir(partial, {"store": str(store), MARKER_SOURCES: sources})
        for _, base, files, _, _ in plan:
            for name in files:
                (base / _relative(name)).parent.mkdir(parents=True, exist_ok=True)
        with concurrent.futures.ThreadPoolExecutor(_COPY_WORKERS) as pool:
            futures = [
                pool.submit(_load_unit, objects, base, files, deadline, marker["loaded_at_ns"] - 1)
                for objects, base, files, _, _ in plan
            ]
            results = [future.result() for future in futures]
        loaded = []
        failed = []
        copied: dict[str, dict[str, str]] = {}
        for (_, base, files, label, unit), result in zip(plan, results):
            if result is None:
                loaded.append(files)
                copied.setdefault(label, {})[unit] = _unit_digest(
                    {name: entry[1] for name, entry in files.items()}
                )
                ninja_loaded |= label in ninja_labels
                continue
            _remove_empty_dirs(base, files)
            failed.append(result[0])
            if result[1] is not None:
                bad.setdefault(label, set()).add(result[1])
        if not loaded:
            raise StoreError(
                f"copied none of {len(plan)} units, the first failing because {failed[0]}"
            )
        (partial / COPIED_UNITS).write_text(json.dumps(copied), encoding="utf-8")
        if bad:
            marker["bad_objects"] = {label: sorted(shas) for label, shas in bad.items()}
            (partial / MARKER).write_text(json.dumps(marker), encoding="utf-8")
        os.rename(partial, dest)
        if failed:
            log(f"left out {len(failed)} of {len(plan)} units, the first because {failed[0]}")
        summary.update(
            units=len(loaded),
            files=sum(len(files) for files in loaded),
            bytes=sum(entry[0] for files in loaded for entry in files.values()),
            records=records,
            failed_units=len(failed),
            bad_objects=sum(len(shas) for shas in bad.values()),
        )
        state = f"warm:{newest.name}"
    except (OSError, ValueError, StoreError, TimeoutError) as error:
        log(f"starting cold: {error}")
        shutil.rmtree(partial, ignore_errors=True)
        info: dict = {"store": str(store)}
        if bad:
            info["bad_objects"] = {label: sorted(shas) for label, shas in bad.items()}
        _make_cache_dir(dest, info)
        state = "cold"
        ninja_loaded = False
    if ninja_loaded:
        summary["settled_sources"], summary["changed_sources"] = settle_ninja_sources()
    summary["seconds"] = round(time.monotonic() - start, 1)
    return state, summary


def _loaded_at(source: Path) -> int | None:
    """When ``load`` made the kernel cache directory ``source``, from its marker."""
    marker = _read_marker(source)
    return marker["loaded_at_ns"] if marker is not None else None


def _file_usage(path: Path, loaded_at: int | None) -> tuple[os.stat_result, bool, bool] | None:
    """The status of a file of a kernel cache directory, whether load copied it, and whether read.

    A load gives a file the mtime of its build, as atime too, and the first read after the load
    moves the atime on; a file that the job wrote is newer than the load. So is a file whose mtime
    a library moved when it read the file, as DeepGEMM does with the ``.committed`` file of each of
    its kernels (:func:`_plan_type`).

    Returns:
        None when the file is gone. The other errors are raised, as the origin of the file is
        then not known.
    """
    try:
        info = os.stat(path)
    except FileNotFoundError:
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


def _write_object(
    src: Path, final: Path, sha256: str, size: int, deadline: float, replace: bool = False
) -> None:
    """Copy ``src``, which has the contents ``sha256`` of ``size`` bytes, to the object ``final``.

    The copy is written next to the object, which spreads the files that the jobs storing at the
    same time create over the subdirectories of the objects. Then the copy is linked into place:
    of the jobs that write the same object at the same time, the first one wins and the others
    drop their copies. An object in place is thus not replaced, as on a shared file system,
    replacing a file while another client touches it fails that client's call.

    Args:
        replace: Replace the object at ``final`` with the copy, for an object that is damaged.
    """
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
        if replace:
            os.replace(incoming, final)
        else:
            try:
                os.link(incoming, final)
            except FileExistsError:
                # Another job wrote the same contents first.
                pass
    finally:
        incoming.unlink(missing_ok=True)


def _store_object(src: Path, objects: Path, deadline: float) -> tuple[list, bool]:
    """Copy ``src`` into ``objects`` under its sha256, unless an object has its contents.

    ``src`` is hashed before anything is written, so a file that the pool has costs no write.

    Returns:
        The file's entry in a record, ``[size, sha256, mtime_ns, mode]``, and whether the object
        was in place. A prune can remove an object in place before a record names it, so the
        caller makes sure that it is still there after it writes the record
        (:func:`_restore_in_place`).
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
    _write_object(src, final, sha256, size, deadline)
    return entry, False


def _restore_in_place(objects: Path, found: list[tuple[Path, list]], deadline: float) -> int:
    """Write again each object of ``found`` that is missing, from the job's file of it.

    ``found`` holds the files whose objects were in place before the job wrote the record that
    names them (:func:`_store_object`), each with its entry. A prune can have removed such an
    object since (:func:`prune_pool`). Each directory is listed once: a listing comes from the
    server of a shared file system, but the status of a file can come from what a client kept.

    Returns:
        How many objects were written again.
    """
    by_subdir: dict[str, list[tuple[Path, list]]] = {}
    for file, entry in found:
        by_subdir.setdefault(entry[1][:2], []).append((file, entry))
    restored = 0
    for subdir, items in sorted(by_subdir.items()):
        try:
            names = set(os.listdir(objects / subdir))
        except FileNotFoundError:
            names = set()
        for file, entry in items:
            if entry[1] not in names:
                _write_object(file, objects / subdir / entry[1], entry[1], entry[0], deadline)
                names.add(entry[1])
                restored += 1
    return restored


def _repair_objects(
    objects: Path, repairs: list[tuple[str, Path | None]], deadline: float
) -> tuple[int, int]:
    """Check again the objects that the load found missing or damaged, and mend them.

    ``repairs`` holds the sha256 of each object, with the job's file that can have its contents,
    or None. An object that has its contents now is kept. An object that the job's file has the
    contents of is written again. Another damaged object is removed: the next prune then removes
    the units that name it (:func:`prune_pool`), and a later store adds them again.

    Returns:
        How many objects were written again, and how many damaged ones were removed.
    """
    written = removed = 0
    for sha256, file in repairs:
        final = objects / sha256[:2] / sha256
        try:
            info: os.stat_result | None = os.lstat(final)
        except FileNotFoundError:
            info = None
        if info is not None and stat.S_ISREG(info.st_mode):
            try:
                if _read_file(final, deadline)[0] == sha256:
                    continue
            except FileNotFoundError:
                info = None
        if file is not None:
            try:
                digest, size = _read_file(file, deadline)
            except FileNotFoundError:
                digest, size = None, 0
            if digest == sha256:
                _write_object(file, final, sha256, size, deadline, replace=info is not None)
                written += 1
                continue
        if info is not None and _remove_damaged(final, sha256, deadline):
            removed += 1
    return written, removed


def _remove_damaged(final: Path, sha256: str, deadline: float) -> bool:
    """Remove the object ``final`` unless it has the contents ``sha256`` now.

    Another job can write the object again at the same time (:func:`_repair_objects`). The object
    is therefore moved to a name of this thread first, and checked there. An object that has its
    contents goes back into place.

    Returns:
        Whether a damaged object was removed.
    """
    aside = _temporary(final)
    try:
        os.rename(final, aside)
    except FileNotFoundError:
        return False
    try:
        damaged = _read_file(aside, deadline)[0] != sha256
    except FileNotFoundError:
        return False
    except BaseException:
        _put_back(aside, final)
        raise
    if damaged:
        aside.unlink(missing_ok=True)
        return True
    _put_back(aside, final)
    return False


def _put_back(aside: Path, final: Path) -> None:
    """Link the file ``aside`` to ``final``, unless a file is there, and remove ``aside``."""
    try:
        os.link(aside, final)
    except FileExistsError:
        # Another job wrote the object again.
        pass
    aside.unlink(missing_ok=True)


def _temporary(final: Path) -> Path:
    """A path next to ``final`` that no other thread, process or host writes.

    The name leaves out the name of ``final``, which can be long: a thread writes one such file at
    a time.
    """
    host = socket.gethostname()
    return final.with_name(f".tmp-{host}-{os.getpid()}-{threading.get_ident()}")


def _write_new(final: Path, data: dict) -> bool:
    """Write ``data`` as the read-only file ``final``, unless it exists.

    Of the jobs that write ``final`` at the same time, the first to link its file wins.

    Returns:
        Whether ``final`` holds ``data``, which an earlier try of the same write can have put there.
    """
    incoming = _temporary(final)
    try:
        incoming.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
        os.chmod(incoming, 0o444)
        os.link(incoming, final)
    except FileExistsError:
        try:
            with open(final, encoding="utf-8") as f:
                return json.load(f) == data
        except (OSError, ValueError):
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


_T = TypeVar("_T")


def _try_twice(what: str, function: Callable[..., _T], *args) -> tuple[bool, _T | None]:
    """Call ``function(*args)``, and once more if the file system gives an error.

    On a shared file system, a call can fail while a prune removes files that it uses. A timeout
    or a :class:`StoreError` is not tried again. Each error is logged after ``what``.

    Returns:
        Whether a call returned, and what it returned.
    """
    for last in (False, True):
        try:
            return True, function(*args)
        except (OSError, StoreError) as error:
            frame = traceback.extract_tb(error.__traceback__)[-1]
            log(f"{what} ({frame.name}, line {frame.lineno}): {error}")
            if last or isinstance(error, (StoreError, TimeoutError)):
                break
    return False, None


def _is_copy(files: dict[str, Path], digest: str | None) -> bool:
    """Whether a unit's ``files`` have the contents of the unit that the load copied, ``digest``.

    Raises:
        OSError: A file cannot be read.
    """
    if digest is None:
        return False
    found = {name: _read_file(path, float("inf"))[0] for name, path in files.items()}
    return _unit_digest(found) == digest


@dataclasses.dataclass
class _Plan:
    """What a store adds to one type of units (:func:`_plan_type`).

    Attributes:
        unit_type: The type.
        new: The files of the units that the pool lacks, by unit and path in the cache's directory.
        used: The units of the pool that the job read.
        repairs: The sha256 of each object of the pool that the load found missing or damaged,
            with the job's file that can have its contents, or None (:func:`_repair_objects`).
        new_bytes: The size of the files of ``new``.
    """

    unit_type: UnitType
    new: dict[str, dict[str, Path]]
    used: list[str]
    repairs: list[tuple[str, Path | None]]
    new_bytes: int


def _plan_type(
    store: Path,
    unit_type: UnitType,
    units: dict[str, dict[str, Path]],
    loaded_at: int | None,
    bad: set[str],
    copied: dict[str, str],
) -> _Plan:
    """What a store adds to ``unit_type`` from the job's ``units`` of it.

    A unit that the pool lacks is new, unless the job's copy of it is the one that the load
    copied: a prune or a quarantine then removed it from the pool since, and the job did not build
    it again. The copy is the loaded one when all of its files keep the mtimes that the load gave
    them, or else when it has the contents of the unit that the load copied. A library can move the
    mtime of a file that it only reads (:func:`_file_usage`). A unit with a file that went since the
    store listed it is left out.

    Args:
        loaded_at: When the load made the kernel cache directory (:func:`_file_usage`).
        bad: The objects of the type that the load found missing or damaged, by sha256.
        copied: The digest of each unit of the type that the load copied (:func:`_unit_digest`).

    Raises:
        OSError: The status or the contents of a file cannot be read, so whether the load copied
            it is not known.
    """
    check_pool(store, unit_type)
    present = pool_units(list_records(unit_type))
    new = {}
    used = set()
    new_bytes = 0
    gone = vanished = 0
    for unit, files in units.items():
        usage = [_file_usage(path, loaded_at) for path in files.values()]
        found = [u for u in usage if u is not None]
        if unit in present:
            if any(u[2] for u in found):
                used.add(unit)
            continue
        if len(found) < len(usage):
            vanished += 1
            continue
        if all(u[1] for u in found) or _is_copy(files, copied.get(unit)):
            gone += 1
            continue
        new[unit] = files
        new_bytes += sum(u[0].st_size for u in found)
    repairs: dict[str, Path | None] = {}
    for unit, files in present.items():
        for name, entry in files.items():
            if entry[1] in bad and repairs.get(entry[1]) is None:
                repairs[entry[1]] = units.get(unit, {}).get(name)
    log(
        f"{unit_type.cache.subdir}: {len(new)} new units of {len(units)}, "
        f"{len(used)} of the pool's {len(present)} read, {gone} loaded ones left the pool, "
        f"{vanished} with files that went"
    )
    return _Plan(unit_type, new, sorted(used), sorted(repairs.items()), new_bytes)


def _add_units(
    store: Path, plan: _Plan, publisher: str, info: dict, deadline: float, progress: dict
) -> bool:
    """Store the files of the units ``plan.new`` with a record of them, and a list of ``plan.used``.

    Loads read the records only, so a job that adds no units costs later loads nothing.

    Args:
        progress: What earlier calls for the same plan did, which this call updates. A call that
            follows one that failed goes on from where that one stopped.

    Returns:
        Whether the record and the list hold what the job stores. They do not when another job
        stored either of them first.
    """
    unit_type = plan.unit_type
    path = unit_type.path
    check_pool(store, unit_type)
    record = path / UNITS / f"{publisher}.json"
    uses = path / USES / f"{publisher}.json"
    if "checked" not in progress:
        for written in (record, uses):
            if os.path.lexists(written):
                log(f"not storing: {written} exists")
                return False
        progress["checked"] = True
    for directory in (path / OBJECTS, path / UNITS, path / USES):
        directory.mkdir(mode=0o755, parents=True, exist_ok=True)
    if not (path / TYPE_KEY).exists():
        # Every job of the type writes the same key.
        _write_new(path / TYPE_KEY, {"cache": unit_type.cache.subdir, **unit_type.key})
    header = {**info, "type": unit_type.key}
    if plan.new:
        files = [file for unit_files in plan.new.values() for file in unit_files.values()]
        if "stored" not in progress:
            calls = [(_store_object, file, path / OBJECTS, deadline) for file in files]
            with concurrent.futures.ThreadPoolExecutor(_COPY_WORKERS) as pool:
                progress["stored"] = _run_all(pool, calls)
        stored = progress["stored"]
        if "record" not in progress:
            entries = iter(entry for entry, _ in stored)
            units = {
                unit: {name: next(entries) for name in unit_files}
                for unit, unit_files in plan.new.items()
            }
            progress["record"] = {
                **header,
                "published_at": time.time(),
                "units": units,
                "used": [],
            }
        if not _write_new(record, progress["record"]):
            log(f"not storing: another job stored {record} first")
            return False
        in_place = [(file, entry) for file, (entry, found) in zip(files, stored) if found]
        restored = _restore_in_place(path / OBJECTS, in_place, deadline)
        if restored:
            log(f"wrote again {restored} objects that a prune removed while they were stored")
    if plan.used:
        if "uses" not in progress:
            progress["uses"] = {**header, "published_at": time.time(), "used": plan.used}
        if not _write_new(uses, progress["uses"]):
            log(f"not storing: another job stored {uses} first")
            return False
    return True


def _bad_objects(marker: dict | None) -> dict[str, set[str]]:
    """The objects that a load found missing or damaged, by type name, from its marker."""
    found = marker.get("bad_objects") if marker else None
    if not isinstance(found, dict):
        return {}
    return {
        label: {sha256 for sha256 in shas if isinstance(sha256, str) and _SHA256.fullmatch(sha256)}
        for label, shas in found.items()
        if isinstance(label, str) and isinstance(shas, list)
    }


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
    the load copied and that a prune or a quarantine removed from the pool since is not added
    again, also when a library moved the mtime of a file of it (:func:`_plan_type`). Of the
    objects that the load found missing or damaged (:func:`load_pool`), the ones that the job built
    with the same contents are written again, and the other damaged ones are removed. A job that
    would add more than ``max_bytes`` bytes adds nothing. Nothing else of the pool is removed or
    replaced; :func:`prune_store` removes what no job added or read lately. When the marker of
    ``source``, its list of copied units, or the status of a file, cannot be read, the store does
    not know which files the load copied, and does not store the units concerned. A type is not
    stored when a directory of it cannot be listed, as its units could then miss files. Nor is it
    stored when its processes use a directory outside ``source`` (:attr:`CacheDir.loadable`).

    Each type is stored on its own, and a type that fails is tried once more (:func:`_try_twice`).

    Returns:
        Whether each type was stored whole: its new units, the units of the pool that the job
        read, and the objects that the load found missing or damaged.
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
    # Without the time of the load, the units that the load copied would count as built by the job.
    ok, marker = _try_twice("not storing: cannot read the marker", _read_marker, source, True)
    if not ok:
        return False
    loaded_at = marker["loaded_at_ns"] if marker is not None else None
    copied: dict[str, dict[str, str]] = {}
    if marker is not None:
        # Without them, a unit that the load copied and whose mtime a library moved would count as
        # built by the job.
        ok, copied = _try_twice("not storing: cannot read the copied units", _copied_units, source)
        if not ok:
            return False
    bad = _bad_objects(marker)
    publisher = safe_name(
        "-".join(part for part in (name, scope, f"node{node}") if part), shorten=True
    )
    directories = cache_dirs(source, digests, versions["nvcc"])
    layout = CacheLayout(os.environ, kernel_root=source, digests=digests, nvcc=versions["nvcc"])
    if loaded_at is not None and _atime_moves(source) is False:
        log(
            f"reads do not move atime on in {source}, so the store lists no unit as read: a "
            "prune then removes each unit when no job added it in the last --keep-days days"
        )
    stored = True
    plans = []
    for variable, unit_type in types.items():
        label = _type_name(unit_type)
        directory = layout.dir(variable)
        if not directory.loadable:
            log(f"not storing {label}: the processes use {directory.where}")
            continue
        # A unit with a directory that the search skipped would go into the pool without its files.
        _, units = _try_twice(
            f"not storing {label}", _cache_units, directories[variable], unit_type.cache
        )
        if units is None:
            stored = False
            continue
        if not units and label not in bad:
            continue
        _, plan = _try_twice(
            f"not storing {label}",
            _plan_type,
            store,
            unit_type,
            units,
            loaded_at,
            bad.get(label, set()),
            copied.get(label, {}),
        )
        if plan is None:
            stored = False
            continue
        plans.append(plan)
    new_bytes = sum(plan.new_bytes for plan in plans)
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
    for plan in plans:
        label = _type_name(plan.unit_type)
        if plan.repairs:
            ok, counts = _try_twice(
                f"not mending the objects of {label}",
                _repair_objects,
                plan.unit_type.path / OBJECTS,
                plan.repairs,
                deadline,
            )
            stored &= ok
            if counts is not None:
                log(
                    f"{label}: of {len(plan.repairs)} objects that the load found missing or "
                    f"damaged, wrote {counts[0]} again and removed {counts[1]} damaged ones"
                )
        if plan.new or plan.used:
            ok, added = _try_twice(
                f"not storing {label}", _add_units, store, plan, publisher, info, deadline, {}
            )
            stored &= ok and bool(added)
    elapsed = time.monotonic() - start
    if stored:
        log(f"stored {new_bytes} new bytes as {publisher}, {elapsed:.1f} s")
    else:
        log(f"stored some types of units only, as {publisher}, {elapsed:.1f} s")
    return stored


def _read_uses(path: Path, strict: bool = False) -> tuple[float, list[str]] | None:
    """When the job of the list of read units at ``path`` stored it, and the units.

    Args:
        strict: Raise the errors other than a missing file, instead of skipping the list.

    Returns:
        None when the list is gone, foreign or invalid.
    """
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
    except FileNotFoundError:
        return None
    except OSError as error:
        if strict:
            raise
        log(f"skipping {path}: {error}")
        return None
    except (ValueError, StoreError) as error:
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


def _remove_if_old(path: Path, cutoff: float) -> int | None:
    """Remove ``path`` if it did not change since ``cutoff``; returns its size if removed."""
    try:
        info = os.lstat(path)
        if info.st_mtime < cutoff:
            path.unlink()
            return info.st_size
    except OSError:
        pass
    return None


def _unit_objects(units: dict[str, dict[str, list]]) -> set[str]:
    """The sha256 of each file of ``units``."""
    return {entry[1] for files in units.values() for entry in files.values()}


def prune_pool(unit_type: UnitType, keep_days: float) -> None:
    """Remove the units that no job added or read in the last ``keep_days`` days, and leftovers.

    The lists of read units go into the type's index of when a job last added or read each unit
    (:data:`INDEX`), which loads do not read. Without a valid index, every unit of the pool counts
    as read now. A unit whose objects are missing goes too, once its record is an hour old, so
    that a later store can add the unit again. A record keeps the units that remain and goes with
    the last of them; a quarantined record goes after ``keep_days`` days, and does not keep its
    units in use. An object goes when no record named it for a day (:data:`GRACE_SECONDS`), and an
    unfinished file when it is a day old.

    A store can name an object again while the prune removes it. The prune therefore first gives
    each object that goes another name (:data:`PRUNED`). Then it reads the records that were added
    since it started, and puts back each object that one of them names or that changed since. It
    removes the other objects last.

    Raises:
        OSError: A record, a list of read units or a directory of objects cannot be read. The prune
            then removes nothing, so that it never takes what it could not read for nothing.
    """
    now = time.time()
    horizon = now - keep_days * 24 * 3600
    cutoff = now - GRACE_SECONDS
    records = list_records(unit_type, strict=True)
    objects = unit_type.path / OBJECTS
    uses = []
    for path in _entries(unit_type.path / USES):
        if not path.name.startswith(".") and path.suffix == ".json":
            found = _read_uses(path, strict=True)
            if found is not None:
                uses.append((path, found))
    # The names in each subdirectory of the objects, listed after the records were read. A store
    # writes the objects of a record before the record, except those that it writes again just
    # after (_restore_in_place). An error raises: a missing subdirectory would make its objects
    # count as missing.
    listing = {
        path.name: os.listdir(path)
        for path in _entries(objects)
        if not path.name.startswith(".") and stat.S_ISDIR(os.lstat(path).st_mode)
    }
    in_place = {name.removeprefix(PRUNED) for names in listing.values() for name in names}
    last_used = _read_index(unit_type)
    if last_used is None:
        last_used = {unit: now for record in records for unit in (*record.units, *record.used)}

    def mark(units, at: float) -> None:
        for unit in units:
            last_used[unit] = max(at, last_used.get(unit, at))

    for record in records:
        if not record.quarantined:
            mark((*record.units, *record.used), record.data["published_at"])
    for _, (at, used) in uses:
        mark(used, at)
    live = {unit for unit, at in last_used.items() if at >= horizon}
    # The records that lose units, each with the units that it keeps.
    changes = []
    dropped = set()
    referenced = set()
    remaining = set()
    broken = set()
    for record in records:
        units = record.units
        kept = units
        if record.data["published_at"] < now - PRUNE_INTERVAL:
            kept = {u: files for u, files in kept.items() if _unit_objects({u: files}) <= in_place}
            broken.update(units.keys() - kept.keys())
        if record.data["published_at"] < horizon:
            # A quarantined record keeps no unit, not even one that other records keep in use.
            kept = {} if record.quarantined else {u: f for u, f in kept.items() if u in live}
        if len(kept) < len(units):
            changes.append((record, kept))
            dropped |= _unit_objects({u: f for u, f in units.items() if u not in kept})
            units = kept
        referenced |= _unit_objects(units)
        remaining.update(units)
    # A new mtime starts the grace of the objects that no record will name, before the records
    # change: a load that read a record before then can still copy the record's objects.
    for sha256 in dropped - referenced:
        try:
            os.utime(objects / sha256[:2] / sha256)
        except FileNotFoundError:
            pass
        except OSError as error:
            # Its grace did not start, so the object stays until a later prune.
            log(f"keeping object {sha256}: {error}")
            referenced.add(sha256)
    removed_records = 0
    deleted = set()
    for record, kept in changes:
        try:
            if kept:
                _replace(record.path, {**record.data, "units": kept, "used": []})
            else:
                record.path.unlink()
                deleted.add(record.path.name)
                removed_records += 1
        except OSError as error:
            log(f"cannot prune {record.path}: {error}")
            referenced |= _unit_objects(record.units)
            remaining.update(record.units)
    index = {unit: at for unit, at in sorted(last_used.items()) if at >= horizon}
    try:
        _replace(unit_type.path / INDEX, {"format": FORMAT, "pruned_at": now, "last_used": index})
    except OSError as error:
        log(f"cannot write {unit_type.path / INDEX}: {error}")
    else:
        for path, _ in uses:
            path.unlink(missing_ok=True)
    for path in _entries(objects):
        if path.name.startswith("."):
            _remove_if_old(path, cutoff)
    # The objects that go get another name first; renamed ones that an earlier prune left are
    # finished too.
    renamed = set()
    try:
        for subdir, names in sorted(listing.items()):
            for name in names:
                path = objects / subdir / name
                if name.startswith(PRUNED):
                    renamed.add(subdir)
                elif name.startswith("."):
                    _remove_if_old(path, cutoff)
                elif name not in referenced:
                    try:
                        info = os.lstat(path)
                        if info.st_mtime < cutoff and not stat.S_ISDIR(info.st_mode):
                            os.rename(path, path.with_name(PRUNED + name))
                            renamed.add(subdir)
                    except FileNotFoundError:
                        pass
    except OSError as error:
        log(f"not removing the other objects: {error}")
    # The records that jobs added meanwhile, and those that took the name of a removed one.
    keep_all = False
    if renamed:
        seen = {record.path.name for record in records} - deleted
        try:
            for path in _entries(unit_type.path / UNITS):
                if path.name in seen or path.name.startswith(".") or path.suffix != ".json":
                    continue
                record = read_record(path, unit_type.cache, strict=True)
                if record is not None:
                    referenced |= _unit_objects(record.units)
        except OSError as error:
            log(f"putting back the objects to remove: cannot read the new records: {error}")
            keep_all = True
    removed = []
    for subdir in sorted(renamed):
        directory = objects / subdir
        try:
            names = os.listdir(directory)
        except OSError as error:
            log(f"cannot finish pruning {directory}: {error}")
            continue
        for name in names:
            if not name.startswith(PRUNED):
                continue
            path = directory / name
            sha256 = name[len(PRUNED) :]
            try:
                info = os.lstat(path)
                if keep_all or sha256 in referenced or info.st_mtime >= cutoff:
                    try:
                        os.link(path, directory / sha256)
                    except FileExistsError:
                        # A store wrote the object again.
                        pass
                    path.unlink()
                else:
                    path.unlink()
                    removed.append(info.st_size)
            except OSError as error:
                log(f"cannot finish pruning {path}: {error}")
    # Unfinished files, and the turns of earlier prunes (_prune_turn).
    for directory in (unit_type.path, unit_type.path / UNITS, unit_type.path / USES):
        for path in _entries(directory):
            if path.name.startswith("."):
                _remove_if_old(path, cutoff)
    for path in _entries(unit_type.path / QUARANTINE_DIR):
        if path.name.startswith("."):
            _remove_if_old(path, cutoff)
            continue
        try:
            if not _exists(unit_type.path / UNITS / path.name):
                path.unlink(missing_ok=True)
        except OSError as error:
            log(f"keeping {path}: {error}")
    total = len({unit for record in records for unit in record.units})
    log(
        f"pruned {_type_name(unit_type)}: {len(remaining)} of {total} units kept, "
        f"{removed_records} records and {len(removed)} objects of {sum(removed)} bytes removed, "
        f"{len(broken)} units with missing objects"
    )


def _entries(directory: Path) -> list[Path]:
    """The entries of ``directory``, none when it is missing or not a directory.

    Raises:
        OSError: The directory cannot be listed.
    """
    try:
        return list(directory.iterdir())
    except (FileNotFoundError, NotADirectoryError):
        return []


def store_unit_types(store: Path, failed: list[str] | None = None) -> list[UnitType]:
    """Every type of units in ``store``, whichever nodes it is for.

    Args:
        failed: Gets the path in ``store`` of each directory that cannot be listed and of each type
            whose key cannot be read, which are left out. A type without a key is left out too. A
            store writes the key before the type's first record, so a type without a key goes
            into ``failed`` when it has records.
    """
    caches = {cache.subdir: cache for cache in CACHES}
    types = []

    def fail(path: Path, error: Exception) -> None:
        log(f"cannot search {path}: {error}")
        if failed is not None:
            failed.append(str(path.relative_to(store)))

    def entries(directory: Path) -> list[Path]:
        try:
            return _entries(directory)
        except OSError as error:
            fail(directory, error)
            return []

    for root in entries(store / LAYOUT):
        for directory in entries(root):
            cache = caches.get(directory.name)
            if cache is None:
                continue
            for path in entries(directory):
                try:
                    _check_owned(path / TYPE_KEY)
                    key = json.loads((path / TYPE_KEY).read_text(encoding="utf-8"))
                    if not isinstance(key, dict) or key.pop("cache", None) != cache.subdir:
                        raise StoreError(f"{path / TYPE_KEY} is not the key of a type")
                except (FileNotFoundError, NotADirectoryError):
                    if _has_records(path):
                        fail(path, StoreError(f"{path / TYPE_KEY} is missing, but records are not"))
                    continue
                except (OSError, ValueError, StoreError) as error:
                    fail(path, error)
                    continue
                types.append(UnitType(cache, path, key))
    return types


def _has_records(path: Path) -> bool:
    """Whether the directory ``path`` of a type has records, or cannot be listed to tell."""
    try:
        with os.scandir(path / UNITS) as entries:
            return any(
                entry.name.endswith(".json") and not entry.name.startswith(".") for entry in entries
            )
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError:
        return True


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


def quarantine_units(store: Path, name: str, reason: str) -> tuple[int, list[str]]:
    """Keep later loads from using the units that the jobs of run ``name`` added to the store.

    Every type of units in ``store`` is searched, whichever nodes it is for (:func:`store_unit_types`).
    A type that cannot be searched does not stop the others.

    Returns:
        How many records were quarantined, and the paths in ``store`` of the types and directories
        that could not be searched.
    """
    check_store(store)
    name = safe_name(name)
    mark = json.dumps({"reason": reason, "at": time.time(), "host": socket.gethostname()})
    count = 0
    failed: list[str] = []
    for unit_type in store_unit_types(store, failed):
        try:
            check_pool(store, unit_type)
            for record in list_records(unit_type, strict=True):
                if record.name != name or record.quarantined:
                    continue
                directory = unit_type.path / QUARANTINE_DIR
                directory.mkdir(mode=0o755, exist_ok=True)
                (directory / record.path.name).write_text(mark, encoding="utf-8")
                log(f"quarantined {record.path}: {reason}")
                count += 1
        except (OSError, StoreError) as error:
            log(f"cannot search {unit_type.path}: {error}")
            failed.append(str(unit_type.path.relative_to(store)))
    return count, failed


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
    for variable, path in cache_dirs(source, source_digests(), nvcc_digest(os.environ)).items():
        try:
            units = _cache_units(path, _CACHE_BY_ENV[variable])
        except OSError as error:
            log(f"cannot list {path}: {error}")
            continue
        if not units:
            continue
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
                try:
                    found = _file_usage(path, loaded_at)
                except OSError:
                    found = None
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
            default=os.path.expanduser(os.environ.get(KERNEL_CACHE_DIR_ENV, "")) or None,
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

    commands.add_parser(
        "flashinfer-workspaces",
        help="Print how the ranks of trtllm-llmapi-launch get their FlashInfer workspaces: keep, "
        "unset, share <workspace> or slots <root> (CacheLayout.flashinfer_workspaces).",
    )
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
    if args.command == "flashinfer-workspaces":
        action, path = CacheLayout(os.environ).flashinfer_workspaces()
        print(action if path is None else f"{action} {path}")
        return 0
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
        count, failed = quarantine_units(args.store, args.name, args.reason)
    except (OSError, ValueError, StoreError) as error:
        log(f"not quarantining: {error}")
        return 1
    log(f"quarantined {count} records of {args.name}")
    if failed:
        log(f"could not search {len(failed)} types of units: {', '.join(failed)}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
