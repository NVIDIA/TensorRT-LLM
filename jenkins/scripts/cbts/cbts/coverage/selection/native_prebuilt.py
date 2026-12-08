# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Git runner with deadlines and prebuilt library / Git LFS manifest loader."""

from __future__ import annotations

import contextlib
import json
import os
import re
import subprocess
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from cbts.coverage.selection.native_scopes import EXTERNAL_NAMESPACES

FORMAT = 3
SUPPORTED_FORMATS = frozenset({2, 3, 4, 5})
MANIFEST_NAME = "native_prebuilt_imports.json"
MANIFEST_ENV = "CBTS_NATIVE_PREBUILT_IMPORTS"
GIT_TIMEOUT = 120.0

_CURRENT_DEADLINE: float | None = None
_MANIFEST_OVERRIDE: Path | None = None
_LFS_OID_RE = re.compile(r"oid sha256:([0-9a-f]{64})")


class GitError(RuntimeError):
    """Raised when a git command fails or cannot be executed."""


class GitTimeout(GitError):
    """Raised when a git command exceeds `GIT_TIMEOUT` or the active `git_deadline`."""

    def __init__(self, message: str, *, at_deadline: bool = False) -> None:
        super().__init__(message)
        self.at_deadline = at_deadline


@contextlib.contextmanager
def git_deadline(deadline_at: float | None) -> Iterator[None]:
    """Bound all `run_git` / `git_result` calls within this block to `deadline_at`."""
    global _CURRENT_DEADLINE
    prev = _CURRENT_DEADLINE
    _CURRENT_DEADLINE = deadline_at
    try:
        yield
    finally:
        _CURRENT_DEADLINE = prev


@contextlib.contextmanager
def use_manifest(path: Path | str | None) -> Iterator[None]:
    """Override the prebuilt imports manifest path within this context."""
    global _MANIFEST_OVERRIDE
    prev = _MANIFEST_OVERRIDE
    _MANIFEST_OVERRIDE = Path(path) if path else None
    try:
        yield
    finally:
        _MANIFEST_OVERRIDE = prev


def git_result(
    args: Sequence[str],
    repo_root: Path,
    *,
    allow_exit_1: bool = False,
) -> subprocess.CompletedProcess[str]:
    """Run `git <args>` in `repo_root`, enforcing `GIT_TIMEOUT` and `_CURRENT_DEADLINE`."""
    now = time.monotonic()
    timeout = GIT_TIMEOUT
    at_deadline = False
    if _CURRENT_DEADLINE is not None:
        rem = _CURRENT_DEADLINE - now
        if rem <= 0:
            raise GitTimeout(
                f"git {args[0] if args else ''} deadline exceeded before start",
                at_deadline=True,
            )
        if rem < timeout:
            timeout = rem
            at_deadline = True
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=repo_root,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise GitTimeout(
            f"git {' '.join(args[:3])} timed out after {timeout:.1f}s",
            at_deadline=at_deadline,
        ) from exc
    except OSError as exc:
        raise GitError(f"failed to run git: {exc}") from exc
    if proc.returncode != 0 and not (allow_exit_1 and proc.returncode == 1):
        raise GitError(
            f"git {' '.join(args[:3])} failed (rc={proc.returncode}): {proc.stderr.strip()}"
        )
    return proc


def run_git(args: Sequence[str], repo_root: Path, *, allow_exit_1: bool = False) -> str:
    return git_result(args, repo_root, allow_exit_1=allow_exit_1).stdout


def git_paths(args: Sequence[str], repo_root: Path, *, allow_exit_1: bool = False) -> list[str]:
    out = run_git(args, repo_root, allow_exit_1=allow_exit_1)
    return [line for line in out.splitlines() if line]


def lfs_oid(text: str) -> str | None:
    """Extract the SHA-256 object ID from a Git LFS pointer text, else None."""
    m = _LFS_OID_RE.search(text)
    return m.group(1) if m else None


@dataclass(frozen=True)
class PrebuiltLibrary:
    path: str
    oid: str
    undefined: frozenset[str] = frozenset()
    interface: tuple[str, ...] | None = ()
    compilers: frozenset[str] = frozenset()


@dataclass
class Prebuilt:
    loaded: bool = False
    libraries: dict[str, PrebuiltLibrary] = field(default_factory=dict)
    sources: dict[str, frozenset[str] | None] = field(default_factory=dict)
    stale: set[str] = field(default_factory=set)
    third_party_roots: frozenset[str] = EXTERNAL_NAMESPACES


def _resolve_manifest_path() -> Path | None:
    if _MANIFEST_OVERRIDE is not None:
        return _MANIFEST_OVERRIDE if _MANIFEST_OVERRIDE.is_file() else None
    env = os.environ.get(MANIFEST_ENV, "").strip()
    if env:
        p = Path(env)
        return p if p.is_file() else None
    return None


def _valid_str_list(val: object) -> bool:
    return isinstance(val, list) and all(isinstance(x, str) for x in val)


def _valid_manifest_data(obj_raw: object, tp_raw: object) -> bool:
    if obj_raw is not None:
        if not isinstance(obj_raw, dict):
            return False
        for rec in obj_raw.values():
            if not isinstance(rec, dict):
                return False
            src = rec.get("source")
            if src is not None and (
                not isinstance(src, dict)
                or (src.get("names") is not None and not _valid_str_list(src.get("names")))
            ):
                return False
            lib = rec.get("library")
            if lib is not None:
                if not isinstance(lib, dict):
                    return False
                for k in ("undefined", "interface", "compilers"):
                    if lib.get(k) is not None and not _valid_str_list(lib.get(k)):
                        return False
    if tp_raw is not None:
        if not isinstance(tp_raw, dict):
            return False
        for dep in tp_raw.values():
            if not isinstance(dep, dict):
                return False
            if dep.get("namespaces") is not None and not _valid_str_list(dep.get("namespaces")):
                return False
    return True


def load(
    repo_root: Path,
    read_source: Callable[[str], str | None],
    lfs_files: dict[str, str] | None = None,
    manifest_path: Path | None = None,
) -> Prebuilt:
    """Load the prebuilt imports manifest and match it against the checkout's Git LFS pointers."""
    path = manifest_path or _resolve_manifest_path()
    result = Prebuilt()
    raw_objects: dict[str, dict] = {}
    third_party: dict[str, dict] = {}
    if path is not None and path.is_file():
        with contextlib.suppress(OSError, json.JSONDecodeError):
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("format") in SUPPORTED_FORMATS:
                obj_raw = data.get("objects")
                tp_raw = data.get("third_party")
                if _valid_manifest_data(obj_raw, tp_raw):
                    result.loaded = True
                    raw_objects = obj_raw or {}
                    third_party = tp_raw or {}

    roots = set(EXTERNAL_NAMESPACES)
    for dep_info in third_party.values():
        if isinstance(dep_info, dict):
            for ns in dep_info.get("namespaces") or ():
                if isinstance(ns, str) and ns:
                    roots.add(ns)
    result.third_party_roots = frozenset(roots)

    if lfs_files is None:
        return result

    for rel_path, kind in sorted(lfs_files.items()):
        text = read_source(rel_path) or ""
        oid = lfs_oid(text)
        rec = raw_objects.get(oid) if (oid and result.loaded) else None
        if kind == "source":
            if rec and isinstance(rec.get("source"), dict):
                names = rec["source"].get("names")
                result.sources[rel_path] = frozenset(names) if isinstance(names, list) else None
            else:
                result.sources[rel_path] = None
        elif kind == "library":
            if rec and isinstance(rec.get("library"), dict):
                lib_rec = rec["library"]
                iface = lib_rec.get("interface")
                if lib_rec.get("interface_unread") or not isinstance(iface, list):
                    iface_tuple = None
                else:
                    iface_tuple = tuple(iface)
                result.libraries[rel_path] = PrebuiltLibrary(
                    path=rel_path,
                    oid=oid or "",
                    undefined=frozenset(lib_rec.get("undefined") or ()),
                    interface=iface_tuple,
                    compilers=frozenset(lib_rec.get("compilers") or ()),
                )
            elif result.loaded:
                result.stale.add(rel_path)
    return result
