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
"""Persistent cache of ``cute.compile`` results, shared by the processes and ranks that use it.

``TRTLLM_CUTE_DSL_CACHE_DIR=<dir>`` turns it on. :class:`KernelCache` also keeps a module's
compiled kernels there, so later processes skip tracing them as well.
"""

import atexit
import contextlib
import enum
import functools
import hashlib
import importlib.metadata
import inspect
import io
import os
import re
import stat
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from typing import Protocol

from .._jit_share import _cute_identity, _export_kernel, _load_kernel, _trusted_dir
from ..logger import logger

_CACHE_DIR_ENV = "TRTLLM_CUTE_DSL_CACHE_DIR"
# CuTe DSL releases whose internals the hooks below were checked against; a new nvidia-cutlass-dsl
# pin turns the cache off until it is added here and test_cute_dsl_file_cache.py passes on it.
_TESTED_DSL_VERSIONS = frozenset({"4.8.0"})
_KEY_VERSION = b"tllm-cute-dsl-file-cache-v1"
# The compile option that only names an output location.
_OPTION_PATHS = frozenset({"DumpDir"})
# The CuTe DSL's own post-compile hook, which attaches the TVM-FFI wrapper.
_TVM_FFI_HOOK = "CutlassBaseDSL.compile_and_cache.<locals>.post_compile_hook"
# CuTe DSL settings under which KernelCache neither loads nor stores: compile outputs (KEEP and
# the deprecated KEEP_*, DUMP_DIR, PRINT_*, DRYRUN) or no caching.
_DSL_ENV_NO_REUSE = ("KEEP", "DUMP_", "PRINT_", "DRYRUN", "NO_CACHE", "DISABLE_FILE_CACHING")
# Values that leave a CuTe DSL boolean setting off.
_DSL_ENV_OFF = frozenset({"", "0", "false", "no", "off"})
# cute.compile options that write files beside the result; KernelCache keeps no key holding one.
# The options parser also accepts any prefix of an option name.
_OUTPUT_OPTIONS = (
    "keep-ptx",
    "keep-cubin",
    "keep-sass",
    "dump-dir",
    "remark-output",
    "flatten-locs-output-json-path",
)
_OPTION_NAME = re.compile(r"--([\w-]+)")
_LOCK_WAIT_SECONDS = 5.0

_local = threading.local()
_file_digests: dict[tuple[str, int, int], str] = {}
_dsl_digests: dict[type, bytes] = {}
_stats_lock = threading.Lock()
# Compiles and seconds per outcome (hit, miss, uncached) for the summary at exit.
_stats: dict[str, tuple[int, float]] = {}
_installed = False
# The cache directory once installed, when only this user can write to it (KernelCache).
_kernel_root: str | None = None
_source_digests: dict[str, str] = {}


def _stable(value) -> str:
    """Text of an option value that does not depend on the process."""
    if isinstance(value, (set, frozenset)):
        return repr(sorted(map(str, value)))
    text = repr(value)
    if " at 0x" in text:
        raise ValueError(f"unstable value {text}")
    return text


def _render(value) -> str:
    """Process-independent text of a TVM-FFI argument spec; ValueError when there is none."""
    kind = type(value)
    if kind.__module__.startswith("tvm_ffi"):
        return str(value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return repr(value)
    if isinstance(value, enum.Enum):
        return f"{kind.__qualname__}.{value.name}"
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(map(_render, value)) + "]"
    if isinstance(value, dict):
        return "{" + ",".join(sorted(f"{_render(k)}:{_render(v)}" for k, v in value.items())) + "}"
    if isinstance(value, type) or inspect.isroutine(value):
        return f"<{value.__module__}.{value.__qualname__}>"
    if kind.__module__.startswith("cutlass.base_dsl.tvm_ffi_builder"):
        fields = ",".join(f"{k}={_render(v)}" for k, v in sorted(vars(value).items()))
        return f"{kind.__name__}({fields})"
    return f"{kind.__module__}.{kind.__qualname__}:{_stable(value)}"


def _file_digest(path: str) -> str:
    st = os.stat(path)
    memo = (path, st.st_size, st.st_mtime_ns)
    digest = _file_digests.get(memo)
    if digest is None:
        with open(path, "rb") as f:
            digest = hashlib.sha256(f.read()).hexdigest()
        _file_digests[memo] = digest
    return digest


def _cache_key(backend, ctx, arch: str) -> str:
    """sha256 of what the compile reads: DSL build, traced module, pipeline, settings, call spec."""
    from cutlass.base_dsl.compiler import LinkLibraries

    dsl = backend._dsl
    h = hashlib.sha256(_KEY_VERSION)
    h.update(f"{type(dsl).__qualname__} {type(backend).__qualname__}\0".encode())
    # Digest of the DSL's Python sources and compiler library; the DSL memoizes one instance only.
    if type(dsl) not in _dsl_digests:
        _dsl_digests[type(dsl)] = dsl.get_version().digest()
    h.update(_dsl_digests[type(dsl)])
    buf = io.BytesIO()
    ctx.module.operation.write_bytecode(buf)
    h.update(buf.getvalue())
    # The string the backend compiles with, including any process-wide patches to it.
    h.update(
        f"\0pipeline {dsl.preprocess_pipeline(dsl._get_pipeline(ctx.pipeline), arch)}".encode()
    )
    h.update(f"\0debug {sorted(dsl.compile_options._debug_selectors)}".encode())
    if dsl.compile_options.enable_tvm_ffi:
        # The TVM-FFI wrapper is built after the passes from the call's arguments, not the module.
        spec = dsl._tvm_ffi_args_spec_converter(
            ctx.function_name, ctx.sig, ctx.full_args, ctx.full_kwargs
        )
        display_name = getattr(ctx.funcBody, "__name__", None)
        h.update(f"\0ffi {ctx.function_name} {display_name} {_render(spec)}".encode())
    # The DSL settings that change what is compiled, as the DSL's own JIT cache keys them.
    h.update(f"\0envar {dsl.envar.cache_key_str()}".encode())
    options = dsl.compile_options.options
    for cls, option in sorted(options.items(), key=lambda kv: kv[0].__name__):
        if cls.__name__ not in _OPTION_PATHS:
            h.update(f"\0option {cls.__name__}={_stable(option.value)}".encode())
    h.update(f"\0arch {arch}".encode())
    libs = (s.strip().strip("'") for s in str(options[LinkLibraries].value).split(","))
    for lib in filter(None, libs):
        h.update(f"\0lib {lib} {_file_digest(lib) if os.path.isfile(lib) else '-'}".encode())
    return h.hexdigest()


def _cacheable(dsl) -> bool:
    """False for compiles that write files beside their result or run with DSL caching off."""
    from cutlass.base_dsl.compiler import (
        DeviceTarget,
        FlattenLocsOutputJsonPath,
        KeepCUBIN,
        KeepPTX,
        KeepSASS,
        RemarkOutput,
    )

    envar, options = dsl.envar, dsl.compile_options.options
    if envar.no_cache or envar.disable_file_caching or getattr(envar, "keep_tokens", None):
        return False
    if any((envar.keep_ptx, envar.keep_cubin, envar.keep_sass, envar.keep_ir, envar.keep_ir_clean)):
        return False
    side_outputs = (
        KeepPTX,
        KeepCUBIN,
        KeepSASS,
        DeviceTarget,
        FlattenLocsOutputJsonPath,
        RemarkOutput,
    )
    if any(options[cls].value for cls in side_outputs):
        return False
    # A post-compile hook other than the TVM-FFI wrapper's may read more than the key holds.
    hook = dsl.compiler_provider._post_compile_hook
    expected = _TVM_FFI_HOOK if dsl.compile_options.enable_tvm_ffi else None
    if getattr(hook, "__qualname__", None) != expected:
        raise ValueError(f"unexpected post-compile hook {hook!r}")
    return True


def _load(path: str):
    """The module stored at ``path``, or None when there is none."""
    from cutlass._mlir import ir
    from cutlass.base_dsl.cache_helpers import read_bytecode_and_check_crc32

    try:
        f = open(path, "rb")
    except FileNotFoundError:
        return None
    with f:
        context = ir.Context()
        # The module keeps its context alive, and a threaded context keeps a pool of threads.
        context.enable_multithreading(False)
        with context:
            return read_bytecode_and_check_crc32(f)


def _store(path: str, module) -> tuple[float, float]:
    """Write an entry in the DSL's file-cache format; readers see the whole file or none.

    Returns the seconds spent writing the temporary file and renaming it into place.
    """
    from cutlass.base_dsl.cache_helpers import write_bytecode_with_crc32

    start = time.perf_counter()
    tmp = os.path.join(os.path.dirname(path), f".tmp.{os.getpid()}.{uuid.uuid4().hex}")
    try:
        with open(tmp, "xb") as f:
            write_bytecode_with_crc32(f, module)
        written = time.perf_counter()
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return written - start, time.perf_counter() - written


def _close_lock(fd: int) -> None:
    # The OS can reuse the descriptor even if close reports an error.
    try:
        os.close(fd)
    except OSError as exc:
        logger.warning_once(
            f"[cute_dsl_file_cache] cannot close entry lock: {exc}",
            key="cute_dsl_file_cache.lock.close",
        )


def _create_group_lock(lock: str, directory: str, gid: int) -> None:
    """Publish a fully initialized lock without replacing a concurrent writer's inode."""
    tmp = os.path.join(directory, f".tmp.{os.getpid()}.{uuid.uuid4().hex}")
    fd = os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_RDWR | os.O_CLOEXEC, 0o600)
    try:
        # chmod can widen an inherited ACL mask. Respect the directory's policy instead.
        if "system.posix_acl_default" in os.listxattr(directory) or (
            "system.posix_acl_access" in os.listxattr(fd)
        ):
            raise PermissionError("cannot set group lock permissions under a default ACL")
        if os.fstat(fd).st_gid != gid:
            os.fchown(fd, -1, gid)
        os.fchmod(fd, 0o660)
        info = os.fstat(fd)
        if info.st_gid != gid or stat.S_IMODE(info.st_mode) != 0o660:
            raise PermissionError("cannot set group lock ownership or permissions")
        with contextlib.suppress(FileExistsError):
            os.link(tmp, lock)
    finally:
        _close_lock(fd)
        os.unlink(tmp)


def _open_entry_lock(path: str, shared: bool) -> int:
    # The artifact directory must protect the lock name against replacement too.
    directory, name = os.path.split(path)
    lock = os.path.join(directory, f".{name}.lock")
    flags = os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK
    flags |= os.O_RDONLY if shared else os.O_RDWR
    try:
        return os.open(lock, flags)
    except FileNotFoundError:
        pass
    if path.endswith(".mlir"):
        info = os.stat(directory)
        if info.st_mode & stat.S_IWGRP:
            _create_group_lock(lock, directory, info.st_gid)
            return os.open(lock, flags)
    return os.open(lock, flags | os.O_CREAT, 0o600)


def _acquire_entry_lock(fd: int, shared: bool) -> bool:
    """Always try once. After contention, accept a lock only before the deadline."""
    import fcntl

    mode = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
    deadline = time.monotonic() + _LOCK_WAIT_SECONDS
    first = True
    while first or time.monotonic() < deadline:
        try:
            fcntl.flock(fd, mode | fcntl.LOCK_NB)
        except BlockingIOError:
            first = False
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            time.sleep(min(remaining, 0.02))
        else:
            return first or time.monotonic() < deadline
    return False


@contextlib.contextmanager
def _entry_lock(path: str, *, shared: bool = False) -> Iterator[bool]:
    """Keep the lock inode for all processes. Release even a late lock before fallback."""
    fd = None
    try:
        try:
            fd = _open_entry_lock(path, shared)
            acquired = _acquire_entry_lock(fd, shared)
        except OSError as exc:
            logger.warning_once(
                f"[cute_dsl_file_cache] cannot lock {path}: {exc}",
                key=f"cute_dsl_file_cache.lock.{os.path.dirname(path)}",
            )
            acquired = False
        if acquired:
            yield True
            return
    finally:
        if fd is not None:
            _close_lock(fd)
    yield False


class _Compiled(Protocol):
    ir_module: object | None


def _compile_with_cache(
    path: str | None,
    load_hit: Callable[[str], _Compiled | None],
    compile_fn: Callable[[], _Compiled],
    steps: list[str],
) -> tuple[str, _Compiled]:
    """Keep warm reads lock-free and serialize the recheck, compilation and publication."""
    if path is not None:
        start = time.perf_counter()
        fn = load_hit(path)
        steps.append(f"load {time.perf_counter() - start:.3f}s")
        if fn is not None:
            return "hit", fn

    lock = _entry_lock(path) if path is not None else contextlib.nullcontext(False)
    start = time.perf_counter()
    with lock as locked:
        if path is not None:
            steps.append(f"lock {time.perf_counter() - start:.3f}s")
        if locked and path is not None:
            start = time.perf_counter()
            fn = load_hit(path)
            steps.append(f"reload {time.perf_counter() - start:.3f}s")
            if fn is not None:
                return "hit", fn
        start = time.perf_counter()
        fn = compile_fn()
        steps.append(f"compile {time.perf_counter() - start:.3f}s")
        if locked and path is not None and fn.ir_module is not None:
            try:
                write, rename = _store(path, fn.ir_module)
                steps.append(f"write {write:.3f}s, rename {rename:.3f}s")
            except Exception as e:  # noqa: BLE001 - a failed store must never fail the compile
                logger.warning_once(
                    f"[cute_dsl_file_cache] entries are not stored in {os.path.dirname(path)} "
                    f"({type(e).__name__}: {e})",
                    key="cute_dsl_file_cache.store",
                )
    return ("uncached" if path is None else "miss"), fn


def _record(outcome: str, function_name: str, key, seconds: float, steps: str) -> None:
    """Log one ``cute.compile`` at DEBUG and count it for the summary at exit."""
    with _stats_lock:
        count, total = _stats.get(outcome, (0, 0.0))
        _stats[outcome] = (count + 1, total + seconds)
    keyed = f" key={key[:16]}" if key else ""
    logger.debug(
        f"[cute_dsl_file_cache] {outcome} {function_name}{keyed} in {seconds:.3f}s ({steps})"
    )


def _log_summary() -> None:
    """One INFO line with this process's hits, misses and uncached compiles and their seconds."""
    with _stats_lock:
        stats = sorted(_stats.items())
    if stats:
        logger.info(
            "[cute_dsl_file_cache] cute.compile calls: "
            + ", ".join(f"{outcome} {count} ({total:.1f}s)" for outcome, (count, total) in stats)
        )


def install_cute_dsl_file_cache() -> None:
    """Install the cache when ``TRTLLM_CUTE_DSL_CACHE_DIR`` names a directory."""
    global _installed, _kernel_root
    directory = os.environ.get(_CACHE_DIR_ENV, "")
    if not directory or _installed:
        return
    try:
        import cutlass

        versions = {importlib.metadata.version("nvidia-cutlass-dsl"), cutlass.__version__}
    except (ImportError, AttributeError, importlib.metadata.PackageNotFoundError):
        versions = {None}
    # The installed release and the cutlass package that imports, which PYTHONPATH may change.
    if not versions <= _TESTED_DSL_VERSIONS:
        logger.warning(
            f"[cute_dsl_file_cache] not enabled: CuTe DSL {sorted(map(str, versions))} is not "
            f"{sorted(_TESTED_DSL_VERSIONS)}"
        )
        return
    try:
        # What the hooks below import or call per compile; a missing one leaves the DSL as it is.
        from cutlass._mlir import ir  # noqa: F401
        from cutlass.base_dsl import compile_backend, compiler
        from cutlass.base_dsl.cache_helpers import (  # noqa: F401
            read_bytecode_and_check_crc32,
            write_bytecode_with_crc32,
        )
        from cutlass.base_dsl.compiler import (  # noqa: F401
            DeviceTarget,
            FlattenLocsOutputJsonPath,
            KeepCUBIN,
            KeepPTX,
            KeepSASS,
            LinkLibraries,
            RemarkOutput,
        )
        from cutlass.base_dsl.dsl import BaseDSL
        from cutlass.base_dsl.env_manager import EnvironmentVarManager

        compile_callable = compiler.CompileCallable._compile
        backend_compile = compile_backend.CompilerBackend.compile
        compile_cache_state = compile_backend.CompileCacheState
        for owner, name in (
            (EnvironmentVarManager, "cache_key_str"),
            (BaseDSL, "get_version"),
            (BaseDSL, "preprocess_pipeline"),
            (BaseDSL, "_get_pipeline"),
            (compile_backend.CompilerBackend, "_resolve_compile_gpu_arch"),
            (compile_backend.CompilerBackend, "_validate_compile"),
            (compile_backend.CompilerBackend, "_validate_execution_target"),
            (compile_backend.CompilerBackend, "_build_compiled_function"),
        ):
            getattr(owner, name)
    except (ImportError, AttributeError) as e:
        logger.warning(f"[cute_dsl_file_cache] not enabled, unexpected CuTe DSL layout: {e}")
        return
    directory = os.path.abspath(os.path.expanduser(directory))
    try:
        os.makedirs(directory, exist_ok=True)
    except OSError as e:
        logger.warning(f"[cute_dsl_file_cache] not enabled, directory {directory} unusable: {e}")
        return

    def load_hit(backend, ctx, path):
        """The compiled function of the entry at ``path``, or None when there is no usable one."""
        try:
            module = _load(path)
            if module is None:
                return None
            backend._validate_compile(ctx)
            arch = backend._resolve_compile_gpu_arch()
            backend._validate_execution_target(arch)
            state = compile_cache_state(module=module, cache_hit=True, load_from_file_cache=True)
            return backend._build_compiled_function(ctx, arch, state)
        except Exception as e:  # noqa: BLE001 - an unusable entry must never stop a compile
            logger.warning_once(
                f"[cute_dsl_file_cache] {ctx.function_name}: entry {os.path.basename(path)} "
                f"unusable ({type(e).__name__}: {e}), compiling",
                key=f"cute_dsl_file_cache.entry.{path}",
            )
            return None

    @functools.wraps(compile_callable)
    def compile_marked(self, *args, **kwargs):
        _local.depth = getattr(_local, "depth", 0) + 1
        try:
            return compile_callable(self, *args, **kwargs)
        finally:
            _local.depth -= 1

    @functools.wraps(backend_compile)
    def compile_cached(self, ctx):
        """``CompilerBackend.compile`` that serves ``cute.compile`` calls from the directory."""
        # Only cute.compile calls; the DSL's own JIT cache covers the rest.
        if not getattr(_local, "depth", 0) or ctx.cache_enabled:
            return backend_compile(self, ctx)
        dsl = self._dsl
        start = time.perf_counter()
        key = None
        try:
            if _cacheable(dsl):
                key = _cache_key(self, ctx, self._resolve_compile_gpu_arch())
        except Exception as e:  # noqa: BLE001 - a key failure must never stop a compile
            logger.warning_once(
                f"[cute_dsl_file_cache] {ctx.function_name} is not cached: no key "
                f"({type(e).__name__}: {e})",
                key=f"cute_dsl_file_cache.key.{ctx.function_name}",
            )
        steps = [f"key {time.perf_counter() - start:.3f}s"]
        path = os.path.join(directory, f"{dsl.name.lower()}_{key}.mlir") if key else None
        outcome, fn = _compile_with_cache(
            path, functools.partial(load_hit, self, ctx), lambda: backend_compile(self, ctx), steps
        )
        _record(outcome, ctx.function_name, key, time.perf_counter() - start, ", ".join(steps))
        return fn

    compiler.CompileCallable._compile = compile_marked
    compile_backend.CompilerBackend.compile = compile_cached
    atexit.register(_log_summary)
    _installed = True
    if _trusted_dir(directory):
        _kernel_root = directory
    else:
        logger.warning(
            f"[cute_dsl_file_cache] compiled kernels are not kept: {directory} must be a "
            "directory of this user that other users cannot write to"
        )
    logger.info(f"[cute_dsl_file_cache] cute.compile results are cached in {directory}")


def _dsl_env() -> str | None:
    """The ``CUTE_DSL_*`` settings, or None when one asks for compile outputs or no caching."""
    items = sorted((k, v) for k, v in os.environ.items() if k.startswith("CUTE_DSL_"))
    for k, v in items:
        if v.strip().lower() not in _DSL_ENV_OFF and any(s in k for s in _DSL_ENV_NO_REUSE):
            return None
    return repr(items)


def _writes_files(text: str) -> bool:
    """Whether ``text`` holds a compile option that writes files, in full or abbreviated."""
    return any(o.startswith(n) for n in _OPTION_NAME.findall(text) for o in _OUTPUT_OPTIONS)


def _source_digest(directory: str) -> str:
    """sha256 of the ``.py`` files in ``directory``."""
    digest = _source_digests.get(directory)
    if digest is None:
        h = hashlib.sha256()
        for name in sorted(os.listdir(directory)):
            if name.endswith(".py"):
                with open(os.path.join(directory, name), "rb") as f:
                    h.update(name.encode() + b"\0" + f.read())
        digest = _source_digests[directory] = h.hexdigest()
    return digest


class KernelCache(dict):
    """A module's ``key -> cute.compile result`` dict backed by ``TRTLLM_CUTE_DSL_CACHE_DIR``.

    A lookup that misses loads the kernel a process stored for the key, so the caller neither
    traces nor compiles it; storing a kernel exports it. An entry is keyed on ``owner``, the
    ``repr`` of the key (keys whose ``repr`` holds an object address or a compile option that
    writes files, such as ``--keep-ptx`` in the caller's extra options, are not kept), the
    ``CUTE_DSL_*`` settings, the TensorRT-LLM and CuTe DSL versions, the GPU's compute capability
    and the ``.py`` files beside ``source_file``. It is used only once the cache is installed, in a
    directory only this user can write to. A load or export that fails leaves the caller compiling
    as without the cache.
    """

    def __init__(self, owner: str, source_file: str):
        super().__init__()
        self.owner = owner
        self.sources = os.path.dirname(os.path.abspath(source_file))
        self._unusable: set[str] = set()

    def _paths(self, key):
        env = _dsl_env()
        text = repr(key)
        if _kernel_root is None or env is None or " at 0x" in text:
            return None
        if _writes_files(text):
            return None
        try:
            identity = (
                f"{_KEY_VERSION.decode()}|{_cute_identity()}|{env}|"
                f"{_source_digest(self.sources)}|{self.owner}|{text}"
            )
        except Exception:  # noqa: BLE001 - no key: the caller compiles as without the cache
            return None
        name = "k" + hashlib.sha256(identity.encode()).hexdigest()[:32]
        base = os.path.join(_kernel_root, "kernels", name)
        return name, base + ".o", base + ".json"

    def __missing__(self, key):
        paths = self._paths(key)
        if paths is None or paths[1] in self._unusable or not os.path.exists(paths[1]):
            raise KeyError(key)
        name, obj, meta = paths
        if not _trusted_dir(os.path.dirname(obj)):
            logger.warning_once(
                f"[cute_dsl_file_cache] untrusted kernel directory {os.path.dirname(obj)}",
                key=f"cute_dsl_file_cache.untrusted.{os.path.dirname(obj)}",
            )
            raise KeyError(key)
        with _entry_lock(obj, shared=True) as locked:
            if not locked:
                raise KeyError(key)
            try:
                kernel = _load_kernel(obj, name, meta)
            except Exception as e:  # noqa: BLE001 - an unusable entry must never stop a compile
                self._unusable.add(obj)
                logger.warning_once(
                    f"[cute_dsl_file_cache] {self.owner}: entry {name} unusable "
                    f"({type(e).__name__}: {e}), compiling",
                    key=f"cute_dsl_file_cache.entry.{obj}",
                )
                raise KeyError(key) from None
        dict.__setitem__(self, key, kernel)
        logger.debug(f"[cute_dsl_file_cache] loaded {self.owner} {name}")
        return kernel

    def __contains__(self, key) -> bool:
        return self.get(key) is not None

    def get(self, key, default=None):
        try:
            return self[key]
        except KeyError:
            return default

    def __setitem__(self, key, kernel) -> None:
        dict.__setitem__(self, key, kernel)
        paths = self._paths(key)
        if paths is None:
            return
        name, obj, meta = paths
        if os.path.exists(obj) and obj not in self._unusable:
            return
        try:
            os.makedirs(os.path.dirname(obj), exist_ok=True)
            if not _trusted_dir(os.path.dirname(obj)):
                raise PermissionError("other users can write to its directory")
            with _entry_lock(obj) as locked:
                if not locked or (os.path.exists(obj) and obj not in self._unusable):
                    return
                _export_kernel(kernel, obj, name, meta)
        except Exception as e:  # noqa: BLE001 - the kernel works here; later processes compile it
            logger.warning_once(
                f"[cute_dsl_file_cache] {self.owner}: kernels are not stored "
                f"({type(e).__name__}: {e})",
                key=f"cute_dsl_file_cache.export.{self.owner}",
            )
            return
        self._unusable.discard(obj)
        logger.debug(f"[cute_dsl_file_cache] stored {self.owner} {name}")
