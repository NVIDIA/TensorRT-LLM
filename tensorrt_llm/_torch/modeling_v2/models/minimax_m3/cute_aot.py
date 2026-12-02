# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compile-or-load cache for the MiniMax-M3.1-Flash CuTe DSL kernels.

``compile_or_load(key, compile_fn)`` returns the compiled function of a CuTe DSL kernel without compiling it when
``TRTLLM_M31_CUTE_AOT_DIR`` holds its exported object: ``<dir>/<toolchain>/<digest>.o``. The toolchain names the CuTe
DSL and TVM-FFI versions and the GPU architecture; the digest is that of ``key`` and of the contents of ``sources``.
``key`` must name everything the compile specializes on (kernel, constexpr arguments, argument dtypes / static shapes
/ alignments, compile options), since an object is served for any compile under the same key; ``sources`` are the
files whose code the kernel is built from (its module and the modules it traces), so an edited kernel no longer matches
its old object. The key also carries the process's CuTe DSL settings (``CUTE_DSL_*`` other than directories and
logging), which kernel modules may read when they are traced: objects are exported under the serving environment, and
a process with other settings compiles.
Without an object, ``compile_fn()`` runs and one ``[M31_CUTE_AOT] compile <key>`` line is logged, so a run can count
the kernels that compiled in-process.

No objects ship with the package: without ``TRTLLM_M31_CUTE_AOT_DIR`` every kernel compiles in-process.
``TRTLLM_M31_CUTE_AOT_EXPORT_DIR`` exports every kernel this process compiles there (``<toolchain>/<digest>.o`` +
``.h``, and ``<digest>.key`` holding the key and the source digests), the layout ``TRTLLM_M31_CUTE_AOT_DIR`` reads.
``TRTLLM_M31_CUTE_AOT_DISABLE=1`` always compiles.

The served object is the exported compile of the same kernel source under the same key and toolchain, so its device
code is that of the in-process compile. A kernel compiled with TVM-FFI is exported and loaded as a TVM-FFI function
(``tvm_ffi=True``); its calling convention is then TVM-FFI's.
"""

import functools
import hashlib
import importlib.util
import inspect
import os
import tempfile
import threading
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

from tensorrt_llm.logger import logger

# The three switches are read when a key is first compiled or loaded in this process (once ``arm`` ran), never for a
# key already resolved; none of them changes the device code a kernel runs.

#: TRTLLM_M31_CUTE_AOT_DIR: the directory of exported objects (``<dir>/<toolchain>/<digest>.o``).
#: Why it exists: the M3.1-Flash ModelCores compile their CuTe DSL kernels in-process at load; an object exported from
#: the same kernel source under the same key and toolchain loads instead, with the same device code, and saves that
#: time. Default: off (unset): every kernel compiles in-process; no objects ship with the package.
#: Turn it on: when load time matters and the directory holds objects exported (TRTLLM_M31_CUTE_AOT_EXPORT_DIR) for
#: this CuTe DSL / TVM-FFI version, GPU architecture and kernel source; a missing, stale or foreign object compiles.
DIR_ENV = "TRTLLM_M31_CUTE_AOT_DIR"
#: TRTLLM_M31_CUTE_AOT_EXPORT_DIR: export every kernel this process compiles into this directory, in the layout
#: TRTLLM_M31_CUTE_AOT_DIR reads. Why it exists: it is the only producer of those objects.
#: Default: off (unset): nothing is written.
#: Turn it on: for one run under the serving environment (same toolchain, GPU and ``CUTE_DSL_*`` settings) that builds
#: the directory later deployments load from.
EXPORT_DIR_ENV = "TRTLLM_M31_CUTE_AOT_EXPORT_DIR"
#: TRTLLM_M31_CUTE_AOT_DISABLE: 1 / true / on / yes compiles every kernel even when TRTLLM_M31_CUTE_AOT_DIR is set.
#: Why it exists: to rule out a loaded object while debugging a kernel, without changing the environment that sets the
#: directory. Default: off.
#: Turn it on: only to compare a run on loaded objects with one on in-process compiles (unsetting
#: TRTLLM_M31_CUTE_AOT_DIR does the same).
DISABLE_ENV = "TRTLLM_M31_CUTE_AOT_DISABLE"

# The shared CuTe DSL Blackwell helpers the kernels trace (``tensorrt_llm._torch.kernels.blackwell``): part of the
# ``sources`` of every kernel that imports them. Resolved without importing the package.
BLACKWELL_DIR = Path(
    importlib.util.find_spec("tensorrt_llm._torch.kernels.blackwell").origin
).parent

_lock = threading.RLock()
_loaded: Dict[Tuple[str, str], Any] = {}
_counts = {"loaded": 0, "compiled": 0}


# Objects are looked up only after a model that uses them arms the loader (``arm``, before the model builds its
# kernels); until then every key compiles in-process with no lookup, export or log line.
_armed = False


def arm() -> None:
    """Serve objects from ``TRTLLM_M31_CUTE_AOT_DIR`` (and export, with ``TRTLLM_M31_CUTE_AOT_EXPORT_DIR``) in this
    process."""
    global _armed
    _armed = True


def _disabled() -> bool:
    return os.environ.get(DISABLE_ENV, "0").strip().lower() in ("1", "true", "on", "yes")


def toolchain() -> str:
    """The toolchain an exported object is valid for: the CuTe DSL and TVM-FFI versions and this GPU's architecture."""
    import importlib.metadata as md

    import torch

    def version(dist: str) -> str:
        try:
            return md.version(dist)
        except md.PackageNotFoundError:
            return "none"

    major, minor = torch.cuda.get_device_capability()
    return f"cutedsl-{version('nvidia-cutlass-dsl')}-tvmffi-{version('apache-tvm-ffi')}-sm{major}{minor}"


def digest(key: str) -> str:
    """The file stem of ``key``'s object (also its symbol prefix, which must be a C identifier)."""
    return "k" + hashlib.sha256(key.encode()).hexdigest()[:32]


_ENV_PREFIXES = ("CUTE_DSL_",)
_ENV_IGNORED_SUFFIXES = (
    "_DIR",
    "_PATH",
    "_LOG_LEVEL",
    "_LOG_TO_CONSOLE",
    "_LOG_TO_FILE",
    "_DISABLE_FILE_CACHING",
)


def env_settings() -> Tuple[Tuple[str, str], ...]:
    """The environment settings a traced kernel module may read (see the module docstring), sorted."""
    return tuple(
        sorted(
            (k, v)
            for k, v in os.environ.items()
            if k.startswith(_ENV_PREFIXES) and not k.endswith(_ENV_IGNORED_SUFFIXES)
        )
    )


def full_key(key: str, sources: Sequence[str] = ()) -> str:
    """``key`` with a digest of the source files' contents and the environment settings appended (the string
    ``digest`` is taken of). Only the file contents count, not where the files are installed."""
    if sources:
        combined = hashlib.sha256(" ".join(sorted(_file_sha(str(src)) for src in sources)).encode())
        key = f"{key} | src {len(sources)} files {combined.hexdigest()[:16]}"
    env = env_settings()
    return f"{key} | env {' '.join(f'{k}={v}' for k, v in env)}" if env else key


_file_shas: Dict[str, str] = {}
_tree_files: Dict[Tuple[str, ...], Tuple[str, ...]] = {}


def py_files(*dirs: str) -> Tuple[str, ...]:
    """Every ``.py`` file under ``dirs`` (sorted): ``sources`` for kernels that trace code from these trees."""
    found = _tree_files.get(dirs)
    if found is None:
        found = _tree_files[dirs] = tuple(
            sorted(str(f) for d in dirs for f in Path(d).rglob("*.py"))
        )
    return found


def _file_sha(path: str) -> str:
    sha = _file_shas.get(path)
    if sha is None:
        sha = _file_shas[path] = hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]
    return sha


def object_path(key: str, tool: Optional[str] = None) -> Optional[Path]:
    """The object of a full key (``full_key``) under ``TRTLLM_M31_CUTE_AOT_DIR``; None when that is unset."""
    root = os.environ.get(DIR_ENV)
    if not root:
        return None
    return Path(root) / (tool or toolchain()) / f"{digest(key)}.o"


def _load(path: Path, symbol: str, tvm_ffi: bool) -> Any:
    from cutlass.cute.runtime import load_module

    return getattr(load_module(str(path), enable_tvm_ffi=tvm_ffi), symbol)


def _export(compiled: Any, key: str, tool: str, symbol: str, tvm_ffi: bool) -> None:
    """Export into a private directory, then rename each file into place: every rank of a role may export the same
    (identical) object concurrently, and a reader never sees a partial file."""
    out = Path(os.environ[EXPORT_DIR_ENV]) / tool
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out, prefix=f".{symbol}.") as tmp:
        if tvm_ffi:
            compiled.export_to_c(
                os.path.join(tmp, f"{symbol}.o"),
                function_name=symbol,
                export_only_tvm_ffi_symbols=True,
            )
        else:
            compiled.export_to_c(tmp, symbol, function_prefix=symbol)
        Path(tmp, f"{symbol}.key").write_text(key + "\n")
        for name in sorted(os.listdir(tmp)):
            os.replace(os.path.join(tmp, name), out / name)


def compile_or_load(
    key: str, compile_fn: Callable[[], Any], *, sources: Sequence[str] = (), tvm_ffi: bool = False
) -> Any:
    """The compiled function of ``key`` built from ``sources``: the object under ``TRTLLM_M31_CUTE_AOT_DIR`` when
    there is one, else ``compile_fn()``."""
    if not _armed:
        with _lock:
            cached = _loaded.get(("", key))
            if cached is None:
                cached = _loaded[("", key)] = compile_fn()
            return cached
    tool = toolchain()
    key = full_key(key, sources)
    with _lock:
        cached = _loaded.get((tool, key))
        if cached is not None:
            return cached
        symbol = digest(key)
        path = object_path(key, tool)
        compiled = None
        if not _disabled() and path is not None and path.is_file():
            try:
                compiled = _load(path, symbol, tvm_ffi)
                _counts["loaded"] += 1
            except Exception as e:  # noqa: BLE001  (a stale or foreign object falls back to compiling)
                logger.warning(f"[M31_CUTE_AOT] stale {path.name} for {key}: {e!r}")
        if compiled is None:
            logger.info(f"[M31_CUTE_AOT] compile {key}")
            compiled = compile_fn()
            _counts["compiled"] += 1
            if os.environ.get(EXPORT_DIR_ENV):
                _export(compiled, key, tool, symbol, tvm_ffi)
        _loaded[(tool, key)] = compiled
        return compiled


def cached_compile(
    name: str, sources: Callable[[], Sequence[str]], *, tvm_ffi: bool = False
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Decorate a function that builds and compiles one kernel from hashable arguments (in place of
    ``functools.cache``): each argument set is compiled or loaded once per process through ``compile_or_load``, keyed
    by ``name`` and the arguments' reprs (bound to the signature, defaults applied)."""

    def decorate(fn: Callable[..., Any]) -> Callable[..., Any]:
        signature = inspect.signature(fn)

        @functools.cache
        def compiled(*args: Any, **kwargs: Any) -> Any:
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            key = f"{name} " + " ".join(f"{k}={v!r}" for k, v in bound.arguments.items())
            return compile_or_load(
                key, lambda: fn(*args, **kwargs), sources=sources(), tvm_ffi=tvm_ffi
            )

        return functools.wraps(fn)(compiled)

    return decorate


def counts() -> Dict[str, int]:
    """How many kernels this process loaded from objects and compiled."""
    return dict(_counts)
