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
"""Share compiled FlashInfer NVCC JIT modules between isolated MPI ranks.

``trtllm-llmapi-launch`` and ``MpiPoolSession`` give every rank its own
FlashInfer workspace (``rank-N``) so concurrent ranks never race on generated
sources, downloaded headers, or ninja build directories. Keeping the compiled
``.so`` outputs strictly per-rank forces every additional slot (other TP/EP
ranks, concurrent single-GPU servers, or prefetched test workers) to recompile
identical FlashInfer modules from scratch.

This module installs a lock-free read-through pool for compiled ``JitSpecNvcc``
shared libraries in a ``jit_modules`` directory beside the ``rank-N`` slots.
Compilation always stays inside each rank's private workspace. After a local
build succeeds, the rank records the exact compiler fingerprint, normalized
``build.ninja`` digest, and ninja dependency graph (``(size, mtime_ns)`` for
shared host/package files and SHA-256 for workspace-local files) and publishes
the ``.so`` and manifest with atomic renames. Peer ranks verify every recorded
dependency and the ``.so`` SHA-256 before loading; any mismatch or I/O error
falls back to a normal private build.
"""

import functools
import hashlib
import inspect
import json
import os
import platform
import re
import shlex
import stat
import subprocess
import sys
import threading
import uuid
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from ..logger import logger

_POOL_DIR_NAME = "jit_modules"
_MANAGED_ENV = "TRTLLM_FLASHINFER_WORKSPACE_MANAGED"
_WORKSPACE_ENV = "FLASHINFER_WORKSPACE_BASE"
_DISABLE_ENV = "TRTLLM_FLASHINFER_SHARED_JIT_MODULES"
_DISABLE_JIT_ENV = "FLASHINFER_DISABLE_JIT"
_INSTALLED_MARKER = "_trtllm_shared_jit_pool"
_WORKSPACE_PLACEHOLDER = "<FLASHINFER_WORKSPACE_BASE>"
_SCHEMA_VERSION = 1
_ALLOWED_NINJA_RULES = frozenset({"compile", "cuda_compile", "link", "nvcc_link"})
_NINJA_DEPS_TIMEOUT_S = 30.0
_COMPILER_VERSION_TIMEOUT_S = 10.0

_RULE_RE = re.compile(r"^rule\s+(\S+)\s*$")
_VAR_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$")
_BUILD_RE = re.compile(r"^build\s+(.+?):\s+(\S+)\s+(.*)$")
_DEPS_HEADER_RE = re.compile(
    r"^(?P<target>.+): #deps (?P<count>\d+), deps mtime \d+ \((?P<state>[A-Z]+)\)$"
)

_local = threading.local()


class _NvccSpec(Protocol):
    name: str
    sources: Sequence[Path]
    ninja_path: Path
    build_dir: Path
    jit_library_path: Path
    lock_path: Path
    aot_path: Path

    def write_ninja(self) -> None: ...

    def try_load(self) -> Any: ...

    def load(self, so_path: Path | None = None) -> Any: ...


@dataclass(frozen=True)
class _PreparedSpec:
    name: str
    ninja_digest: str
    compiler_fingerprint: str
    entry_dir: Path
    compile_targets: tuple[str, ...]


def _is_trusted_dir(path: Path) -> bool:
    """Return whether ``path`` is a real directory owned by us and not world-writable."""
    if not hasattr(os, "geteuid"):
        return False
    try:
        st = os.lstat(path)
    except OSError:
        return False
    return (
        stat.S_ISDIR(st.st_mode) and st.st_uid == os.geteuid() and (st.st_mode & stat.S_IWOTH) == 0
    )


def _ensure_trusted_dir(path: Path) -> bool:
    """Create ``path`` (mode 0700) if missing and verify it is trusted."""
    if not path.exists():
        try:
            path.mkdir(mode=0o700, parents=True, exist_ok=True)
        except OSError:
            return False
    return _is_trusted_dir(path)


def resolve_shared_jit_dir(environ: Mapping[str, str] | None = None) -> Path | None:
    """Return the shared JIT module pool for this process, or None when not applicable.

    The pool exists only for TensorRT-LLM-managed persistent ``rank-N``
    workspaces whose parent directory is owned by the current user and not
    world-writable. ``TRTLLM_FLASHINFER_SHARED_JIT_MODULES=0`` disables the pool.

    Args:
        environ: Environment to read; defaults to ``os.environ``.
    """
    env = os.environ if environ is None else environ
    if env.get(_DISABLE_ENV, "1") == "0":
        return None
    if env.get(_MANAGED_ENV) != "1":
        return None
    workspace = env.get(_WORKSPACE_ENV)
    if not workspace:
        return None
    workspace_path = Path(workspace)
    if not workspace_path.name.startswith("rank-"):
        return None
    parent = workspace_path.parent
    if parent.exists() and not _is_trusted_dir(parent):
        logger.debug(
            f"Skipping shared FlashInfer JIT pool because {parent} is not a trusted directory"
        )
        return None
    shared = parent / _POOL_DIR_NAME
    if shared.exists() and not _is_trusted_dir(shared):
        logger.debug(
            f"Skipping shared FlashInfer JIT pool because {shared} is not a trusted directory"
        )
        return None
    return shared


def _workspace_prefixes(workspace_base: Path) -> tuple[str, ...]:
    raw = str(workspace_base).rstrip(os.sep)
    resolved = str(workspace_base.resolve()).rstrip(os.sep)
    prefixes = {p for p in (raw, resolved) if p}
    return tuple(sorted(prefixes, key=len, reverse=True))


def _normalize_ninja_content(content: str, workspace_base: Path) -> str:
    normalized = content
    for prefix in _workspace_prefixes(workspace_base):
        pattern = re.escape(prefix) + r"(?=$|[/\s:,\"'])"
        normalized = re.sub(pattern, _WORKSPACE_PLACEHOLDER, normalized)
    return normalized


def _parse_ninja_metadata(content: str) -> tuple[set[str], list[str], dict[str, str]]:
    unfolded = re.sub(r"\$\r?\n[ \t]*", "", content)
    rules: set[str] = set()
    compile_targets: list[str] = []
    variables: dict[str, str] = {}
    for line in unfolded.splitlines():
        if not line or line.startswith("#") or line[0].isspace():
            continue
        if match := _RULE_RE.match(line):
            rules.add(match.group(1))
        elif match := _BUILD_RE.match(line):
            target = match.group(1).strip()
            rule = match.group(2)
            if rule in ("compile", "cuda_compile"):
                compile_targets.append(target)
        elif match := _VAR_RE.match(line):
            variables[match.group(1)] = match.group(2).strip()
    return rules, compile_targets, variables


@functools.lru_cache(maxsize=16)
def _tool_version_output(binary: str) -> str | None:
    try:
        argv = shlex.split(binary)
    except ValueError:
        return None
    if not argv:
        return None
    try:
        result = subprocess.run(
            [*argv, "--version"],
            capture_output=True,
            text=True,
            check=True,
            timeout=_COMPILER_VERSION_TIMEOUT_S,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    output = (result.stdout or result.stderr).strip()
    return output or None


def _expand_ninja_var(value: str, variables: Mapping[str, str]) -> str:
    def _replace(match: re.Match[str]) -> str:
        name = match.group(1) or match.group(2)
        return variables.get(name, match.group(0))

    return re.sub(r"\$(?:([A-Za-z_][A-Za-z0-9_]*)|\{([A-Za-z_][A-Za-z0-9_]*)\})", _replace, value)


def _compute_compiler_fingerprint(
    variables: Mapping[str, str],
    flashinfer_version: str,
    tvm_ffi_version: str,
) -> str | None:
    nvcc_raw = variables.get("nvcc", "")
    cxx_raw = variables.get("cxx", "")
    if not nvcc_raw or not cxx_raw:
        return None
    nvcc_bin = _expand_ninja_var(nvcc_raw, variables)
    cxx_bin = _expand_ninja_var(cxx_raw, variables)
    nvcc_ver = _tool_version_output(nvcc_bin)
    cxx_ver = _tool_version_output(cxx_bin)
    if not nvcc_ver or not cxx_ver:
        return None
    payload = json.dumps(
        [
            flashinfer_version,
            tvm_ffi_version,
            platform.machine(),
            f"{sys.version_info.major}.{sys.version_info.minor}",
            nvcc_ver,
            cxx_ver,
        ],
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _is_valid_module_name(name: str) -> bool:
    return bool(name) and name not in (".", "..") and "/" not in name and "\\" not in name


def _is_safe_relpath(rel_path: str) -> bool:
    if not rel_path or os.path.isabs(rel_path):
        return False
    parts = Path(rel_path).parts
    return bool(parts) and ".." not in parts and "." not in parts


def _prepare_spec(
    spec: _NvccSpec,
    shared_dir: Path,
    workspace_base: Path,
    flashinfer_version: str,
    arch: str,
    tvm_ffi_version: str,
    *,
    write_ninja: bool = True,
) -> _PreparedSpec | None:
    if getattr(spec, "embedded_cubin_factory", None) is not None:
        return None
    name = getattr(spec, "name", "")
    if not isinstance(name, str) or not _is_valid_module_name(name):
        return None
    if write_ninja:
        spec.write_ninja()
    try:
        raw_ninja = Path(spec.ninja_path).read_text(encoding="utf-8")
    except OSError:
        return None

    rules, compile_targets, raw_vars = _parse_ninja_metadata(raw_ninja)
    if not compile_targets or not rules or not rules.issubset(_ALLOWED_NINJA_RULES):
        return None

    normalized_ninja = _normalize_ninja_content(raw_ninja, workspace_base)
    _, _, norm_vars = _parse_ninja_metadata(normalized_ninja)
    if _WORKSPACE_PLACEHOLDER in norm_vars.get("ldflags", ""):
        return None

    compiler_fingerprint = _compute_compiler_fingerprint(
        raw_vars, flashinfer_version, tvm_ffi_version
    )
    if compiler_fingerprint is None:
        return None

    ninja_digest = hashlib.sha256(normalized_ninja.encode("utf-8")).hexdigest()
    key_payload = json.dumps(
        [_SCHEMA_VERSION, name, ninja_digest, compiler_fingerprint],
        separators=(",", ":"),
    )
    entry_key = hashlib.sha256(key_payload.encode("utf-8")).hexdigest()[:32]
    entry_dir = shared_dir / flashinfer_version / arch / name / entry_key
    return _PreparedSpec(
        name=name,
        ninja_digest=ninja_digest,
        compiler_fingerprint=compiler_fingerprint,
        entry_dir=entry_dir,
        compile_targets=tuple(compile_targets),
    )


def _sha256_file(path: Path) -> str | None:
    try:
        data = path.read_bytes()
    except OSError:
        return None
    return hashlib.sha256(data).hexdigest()


def _collect_ninja_deps(
    spec: _NvccSpec,
    compile_targets: tuple[str, ...],
    workspace_base: Path,
    ninja_workdir: Path,
    ninja_file: Path,
) -> tuple[list[list[str | int]], list[list[str]]] | None:
    try:
        result = subprocess.run(
            [
                "ninja",
                "-C",
                str(ninja_workdir.resolve()),
                "-f",
                str(ninja_file.resolve()),
                "-t",
                "deps",
                *compile_targets,
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=_NINJA_DEPS_TIMEOUT_S,
        )
    except (OSError, subprocess.SubprocessError):
        return None

    expected_targets = {str(Path(t).resolve()) for t in compile_targets}
    seen_targets: set[str] = set()
    dep_paths: set[Path] = set()
    current_valid = False
    resolved_workdir = ninja_workdir.resolve()

    for line in result.stdout.splitlines():
        if line.startswith("    "):
            if current_valid:
                dep_raw = line.strip()
                if dep_raw:
                    dep_path = (
                        Path(dep_raw) if os.path.isabs(dep_raw) else resolved_workdir / dep_raw
                    )
                    dep_paths.add(dep_path.resolve())
            continue
        match = _DEPS_HEADER_RE.match(line)
        if not match:
            current_valid = False
            continue
        target_str = match.group("target")
        target_path = (
            Path(target_str) if os.path.isabs(target_str) else resolved_workdir / target_str
        )
        target_resolved = str(target_path.resolve())
        count = int(match.group("count"))
        state = match.group("state")
        if target_resolved in expected_targets:
            if state != "VALID" or count <= 0:
                return None
            seen_targets.add(target_resolved)
            current_valid = True
        else:
            current_valid = False

    if seen_targets != expected_targets:
        return None

    expected_sources = {Path(src).resolve() for src in getattr(spec, "sources", ())}
    if not expected_sources.issubset(dep_paths):
        return None

    workspace_resolved = workspace_base.resolve()
    external_deps: list[list[str | int]] = []
    workspace_deps: list[list[str]] = []

    for dep in sorted(dep_paths):
        try:
            rel = dep.relative_to(workspace_resolved)
        except ValueError:
            try:
                st = os.stat(dep)
            except OSError:
                return None
            external_deps.append([str(dep), st.st_size, st.st_mtime_ns])
        else:
            digest = _sha256_file(dep)
            if digest is None:
                return None
            workspace_deps.append([rel.as_posix(), digest])

    if not external_deps and not workspace_deps:
        return None
    return external_deps, workspace_deps


def _write_bytes_atomically(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temp_path.write_bytes(data)
        os.replace(temp_path, path)
    finally:
        if temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                pass


def _verify_deps(
    external_deps: object,
    workspace_deps: object,
    workspace_base: Path,
) -> bool:
    if not isinstance(external_deps, list) or not isinstance(workspace_deps, list):
        return False
    if not external_deps and not workspace_deps:
        return False

    for item in external_deps:
        if (
            not isinstance(item, list)
            or len(item) != 3
            or not isinstance(item[0], str)
            or not isinstance(item[1], int)
            or not isinstance(item[2], int)
        ):
            return False
        try:
            st = os.stat(item[0])
        except OSError:
            return False
        if st.st_size != item[1] or st.st_mtime_ns != item[2]:
            return False

    workspace_resolved = workspace_base.resolve()
    for item in workspace_deps:
        if (
            not isinstance(item, list)
            or len(item) != 2
            or not isinstance(item[0], str)
            or not isinstance(item[1], str)
            or not _is_safe_relpath(item[0])
        ):
            return False
        candidate = (workspace_resolved / item[0]).resolve()
        try:
            candidate.relative_to(workspace_resolved)
        except ValueError:
            return False
        if _sha256_file(candidate) != item[1]:
            return False

    return True


def _lookup_shared(
    prepared: _PreparedSpec,
    shared_dir: Path,
    workspace_base: Path,
) -> tuple[Path, bytes] | None:
    if not _is_trusted_dir(shared_dir):
        return None
    manifest_path = prepared.entry_dir / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(manifest, dict):
        return None
    if (
        manifest.get("schema_version") != _SCHEMA_VERSION
        or manifest.get("name") != prepared.name
        or manifest.get("ninja_digest") != prepared.ninja_digest
        or manifest.get("compiler_fingerprint") != prepared.compiler_fingerprint
    ):
        return None

    so_relpath = manifest.get("so_relpath")
    so_sha256 = manifest.get("so_sha256")
    if (
        not isinstance(so_relpath, str)
        or not isinstance(so_sha256, str)
        or not _is_safe_relpath(so_relpath)
    ):
        return None

    entry_resolved = prepared.entry_dir.resolve()
    so_path = (entry_resolved / so_relpath).resolve()
    try:
        so_path.relative_to(entry_resolved)
    except ValueError:
        return None

    if not _verify_deps(
        manifest.get("external_deps"), manifest.get("workspace_deps"), workspace_base
    ):
        return None

    try:
        so_bytes = so_path.read_bytes()
    except OSError:
        return None
    if hashlib.sha256(so_bytes).hexdigest() != so_sha256:
        return None
    return so_path, so_bytes


def _publish_shared(
    spec: _NvccSpec,
    prepared: _PreparedSpec,
    shared_dir: Path,
    workspace_base: Path,
    ninja_workdir: Path,
    ninja_file: Path,
) -> bool:
    if not _ensure_trusted_dir(shared_dir):
        return False
    so_src = Path(spec.jit_library_path)
    try:
        so_bytes = so_src.read_bytes()
    except OSError:
        return False
    deps = _collect_ninja_deps(
        spec, prepared.compile_targets, workspace_base, ninja_workdir, ninja_file
    )
    if deps is None:
        return False
    external_deps, workspace_deps = deps

    so_sha256 = hashlib.sha256(so_bytes).hexdigest()
    so_relpath = f"{so_sha256[:16]}/{prepared.name}.so"
    so_dst = prepared.entry_dir / so_relpath

    manifest = {
        "schema_version": _SCHEMA_VERSION,
        "name": prepared.name,
        "ninja_digest": prepared.ninja_digest,
        "compiler_fingerprint": prepared.compiler_fingerprint,
        "so_relpath": so_relpath,
        "so_sha256": so_sha256,
        "external_deps": external_deps,
        "workspace_deps": workspace_deps,
    }
    manifest_bytes = json.dumps(manifest, separators=(",", ":")).encode("utf-8")

    try:
        if _sha256_file(so_dst) != so_sha256:
            _write_bytes_atomically(so_dst, so_bytes)
        _write_bytes_atomically(prepared.entry_dir / "manifest.json", manifest_bytes)
    except OSError as error:
        logger.debug(f"Could not publish shared FlashInfer JIT module {prepared.name}: {error}")
        return False
    return True


def _run_local_build(spec: _NvccSpec, orig_build: Any) -> None:
    prev = getattr(_local, "bypass_build_hook", False)
    _local.bypass_build_hook = True
    try:
        timed_build = getattr(spec, "_timed_build", None)
        if callable(timed_build):
            timed_build()
        else:
            orig_build(spec)
    finally:
        _local.bypass_build_hook = prev


def _tvm_ffi_version() -> str:
    try:
        import tvm_ffi

        return str(getattr(tvm_ffi, "__version__", "unknown"))
    except ImportError:
        return "unknown"


def _load_accepts_so_path(load_fn: Any) -> bool:
    try:
        params = list(inspect.signature(load_fn).parameters.values())
    except (TypeError, ValueError):
        return False
    if any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params):
        return True
    positional = [
        p
        for p in params
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    return len(positional) >= 2


def install_shared_jit_pool() -> bool:
    """Route FlashInfer's ``JitSpecNvcc`` builds through the shared module pool.

    Returns True when the pool was installed. A no-op when the process does not
    use a TensorRT-LLM-managed persistent ``rank-N`` workspace, when the pool is
    disabled, or when FlashInfer does not expose the expected JIT classes.
    """
    shared_dir = resolve_shared_jit_dir()
    if shared_dir is None:
        return False
    try:
        from flashinfer.jit import core as jit_core
        from flashinfer.jit import env as jit_env
    except ImportError:
        return False

    jit_spec_nvcc = getattr(jit_core, "JitSpecNvcc", None)
    file_lock = getattr(jit_core, "FileLock", None)
    workspace_base = getattr(jit_env, "FLASHINFER_BASE_DIR", None)
    workspace_dir = getattr(jit_env, "FLASHINFER_WORKSPACE_DIR", None)
    jit_dir = getattr(jit_env, "FLASHINFER_JIT_DIR", None)
    flashinfer_version = getattr(jit_env, "flashinfer_version", None)
    if (
        jit_spec_nvcc is None
        or file_lock is None
        or workspace_base is None
        or workspace_dir is None
        or jit_dir is None
        or not flashinfer_version
        or not _load_accepts_so_path(getattr(jit_spec_nvcc, "load", None))
    ):
        return False

    workspace_base = Path(workspace_base)
    workspace_dir = Path(workspace_dir)
    jit_dir = Path(jit_dir)
    arch = workspace_dir.name
    if not arch:
        return False

    if getattr(jit_spec_nvcc.build_and_load, _INSTALLED_MARKER, False):
        return True

    tvm_ffi_ver = _tvm_ffi_version()
    orig_build_and_load = jit_spec_nvcc.build_and_load
    orig_build = jit_spec_nvcc.build
    orig_build_jit_specs = getattr(jit_core, "build_jit_specs", None)

    def pooled_build_and_load(self: _NvccSpec) -> Any:
        if os.environ.get(_DISABLE_JIT_ENV):
            return orig_build_and_load(self)

        cached = self.try_load()
        if cached is not None:
            return cached

        with file_lock(self.lock_path, thread_local=False):
            cached = self.try_load()
            if cached is not None:
                return cached

            if os.environ.get(_DISABLE_JIT_ENV):
                orig_build(self, need_lock=False)
                return self.load()

            prepared = _prepare_spec(
                self, shared_dir, workspace_base, flashinfer_version, arch, tvm_ffi_ver
            )
            if prepared is not None:
                hit = _lookup_shared(prepared, shared_dir, workspace_base)
                if hit is not None:
                    so_path, _ = hit
                    try:
                        module = self.load(so_path)
                    except Exception as error:  # noqa: BLE001
                        logger.warning(
                            f"Failed to load shared FlashInfer JIT module {self.name} "
                            f"from {so_path} ({error}); rebuilding locally."
                        )
                    else:
                        logger.debug(
                            f"Reusing shared FlashInfer JIT module {self.name} from {so_path}"
                        )
                        return module

            _run_local_build(self, orig_build)
            if prepared is not None:
                _publish_shared(
                    self,
                    prepared,
                    shared_dir,
                    workspace_base,
                    Path(self.build_dir),
                    Path(self.ninja_path),
                )
            return self.load()

    def pooled_build(self: _NvccSpec, verbose: bool | None = None, need_lock: bool = False) -> None:
        if getattr(_local, "bypass_build_hook", False) or os.environ.get(_DISABLE_JIT_ENV):
            orig_build(self, verbose=verbose, need_lock=need_lock)
            return

        lock = file_lock(self.lock_path, thread_local=False) if need_lock else nullcontext()
        with lock:
            prepared = _prepare_spec(
                self, shared_dir, workspace_base, flashinfer_version, arch, tvm_ffi_ver
            )
            if prepared is not None:
                hit = _lookup_shared(prepared, shared_dir, workspace_base)
                if hit is not None:
                    so_path, so_bytes = hit
                    try:
                        _write_bytes_atomically(Path(self.jit_library_path), so_bytes)
                    except OSError as error:
                        logger.debug(
                            f"Could not materialize shared FlashInfer JIT module {self.name}: {error}"
                        )
                    else:
                        logger.debug(
                            f"Reusing shared FlashInfer JIT module {self.name} from {so_path}"
                        )
                        return

            orig_build(self, verbose=verbose, need_lock=False)
            if prepared is not None:
                _publish_shared(
                    self,
                    prepared,
                    shared_dir,
                    workspace_base,
                    Path(self.build_dir),
                    Path(self.ninja_path),
                )

    setattr(pooled_build_and_load, _INSTALLED_MARKER, True)
    setattr(pooled_build, _INSTALLED_MARKER, True)
    jit_spec_nvcc.build_and_load = pooled_build_and_load
    jit_spec_nvcc.build = pooled_build

    if callable(orig_build_jit_specs) and not getattr(
        orig_build_jit_specs, _INSTALLED_MARKER, False
    ):

        def pooled_build_jit_specs(
            specs: list[Any],
            verbose: bool = False,
            skip_prebuilt: bool = True,
        ) -> None:
            if os.environ.get(_DISABLE_JIT_ENV):
                orig_build_jit_specs(specs, verbose=verbose, skip_prebuilt=skip_prebuilt)
                return

            remaining: list[Any] = []
            prepared_by_id: dict[int, _PreparedSpec] = {}
            for spec in specs:
                if not isinstance(spec, jit_spec_nvcc) or (
                    skip_prebuilt and spec.aot_path.exists()
                ):
                    remaining.append(spec)
                    continue
                with file_lock(spec.lock_path, thread_local=False):
                    prepared = _prepare_spec(
                        spec, shared_dir, workspace_base, flashinfer_version, arch, tvm_ffi_ver
                    )
                    if prepared is not None:
                        hit = _lookup_shared(prepared, shared_dir, workspace_base)
                        if hit is not None:
                            so_path, so_bytes = hit
                            try:
                                _write_bytes_atomically(Path(spec.jit_library_path), so_bytes)
                            except OSError as error:
                                logger.debug(
                                    f"Could not materialize shared FlashInfer JIT module "
                                    f"{spec.name}: {error}"
                                )
                            else:
                                logger.debug(
                                    f"Reusing shared FlashInfer JIT module {spec.name} "
                                    f"from {so_path}"
                                )
                                continue
                        prepared_by_id[id(spec)] = prepared
                    remaining.append(spec)

            if not remaining:
                return

            orig_build_jit_specs(remaining, verbose=verbose, skip_prebuilt=skip_prebuilt)
            batch_ninja = jit_dir / "tmp" / "flashinfer_jit.ninja"
            for spec in remaining:
                prepared = prepared_by_id.get(id(spec))
                if prepared is not None:
                    _publish_shared(
                        spec, prepared, shared_dir, workspace_base, jit_dir, batch_ninja
                    )

        setattr(pooled_build_jit_specs, _INSTALLED_MARKER, True)
        jit_core.build_jit_specs = pooled_build_jit_specs

    logger.info(f"FlashInfer compiled JIT modules are shared across ranks via {shared_dir}")
    return True
