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
"""Writer for `native_build_record_<arch>.json` in post-merge builds."""

from __future__ import annotations

import os
import posixpath
import subprocess
from collections.abc import Callable, Iterable
from pathlib import Path

from cbts.coverage.selection.native_build import ARCHS, FORMAT
from cbts.coverage.selection.native_change_analysis import NATIVE_SOURCE_SUFFIXES
from cbts.coverage.selection.native_checkout import NativeCheckout
from cbts.coverage.selection.native_paste import WORD_RUN_RE

RUN_TIMEOUT = 300


class BuildTreeError(RuntimeError):
    """Raised when the build tree cannot be inspected or a build query fails."""


def _read_text(path: Path) -> str | None:
    try:
        data = path.read_bytes()
    except OSError:
        return None
    return None if b"\0" in data[:8192] else data.decode("utf-8", errors="replace")


def _ninja_deps_lines(build: Path) -> list[str]:
    if not (build / ".ninja_deps").is_file():
        return []
    try:
        res = subprocess.run(
            ["ninja", "-C", str(build), "-t", "deps"],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=RUN_TIMEOUT,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise BuildTreeError(f"ninja -t deps failed in {build}: {exc}") from exc
    if res.returncode != 0:
        raise BuildTreeError(f"ninja -t deps exited with status {res.returncode}")
    return res.stdout.splitlines()


def build_record(
    repo_root: Path,
    build_dir: Path,
    arch: str,
    *,
    run: Callable[[list[str]], Iterable[str]] | None = None,
) -> dict[str, object]:
    """Produce a format-2 build record for `arch` by inspecting `build_dir` under `repo_root`."""
    if arch not in ARCHS:
        raise ValueError(f"unsupported arch {arch!r}; expected one of {ARCHS}")
    repo = repo_root.resolve()
    build = (build_dir if build_dir.is_absolute() else repo / build_dir).resolve()
    if not build.is_dir():
        raise BuildTreeError(f"build directory not found: {build}")

    if (
        run is None
        and not (build / ".ninja_deps").is_file()
        and not (build / "build.ninja").is_file()
        and not (build / "CMakeCache.txt").is_file()
        and not (build / "compile_commands.json").is_file()
    ):
        raise BuildTreeError(f"no Ninja or CMake build metadata found in {build}")

    checkout = NativeCheckout(repo)
    tracked = checkout.tracked_files

    def resolve_key(raw: str) -> tuple[str, Path]:
        abs_p = (Path(raw) if os.path.isabs(raw) else (build / raw)).resolve()
        if abs_p.is_relative_to(repo):
            return abs_p.relative_to(repo).as_posix(), abs_p
        if abs_p.is_relative_to(build):
            return f"cpp/build/{abs_p.relative_to(build).as_posix()}", abs_p
        return abs_p.as_posix(), abs_p

    deps_lines = list(
        run(["ninja", "-C", str(build), "-t", "deps"]) if run else _ninja_deps_lines(build)
    )
    candidates: dict[str, Path] = {}
    for raw_line in deps_lines:
        if raw_line.startswith("    "):
            k, p = resolve_key(raw_line[4:].rstrip("\r\n"))
            candidates[k] = p

    walk_roots = [build]
    if not deps_lines and (repo / "3rdparty").is_dir():
        walk_roots.append(repo / "3rdparty")
    for w_root in walk_roots:
        for root_dir, subdirs, filenames in os.walk(w_root):
            subdirs[:] = sorted(d for d in subdirs if not d.startswith(".") and d != "CMakeFiles")
            for fname in sorted(filenames):
                if fname.endswith(NATIVE_SOURCE_SUFFIXES):
                    k, p = resolve_key(os.path.join(root_dir, fname))
                    candidates.setdefault(k, p)
    if not candidates:
        raise BuildTreeError(f"no build dependencies or generated sources found in {build}")

    generated_files: dict[str, str] = {}
    outside_names: set[str] = set()
    for k, p in sorted(candidates.items()):
        in_build = build != repo and build in p.parents
        if os.path.isabs(k) or k.startswith("3rdparty/") or "_deps" in p.parts:
            if (text := _read_text(p)) is not None:
                outside_names.update(WORD_RUN_RE.findall(text))
            continue
        if (k in tracked and not in_build) or not k.endswith(NATIVE_SOURCE_SUFFIXES):
            continue
        if (text := _read_text(p)) is not None:
            generated_files[k] = text
            if (
                tmpl := checkout.cmake_build.configured.get(posixpath.basename(k))
            ) is not None and not tmpl.endswith(NATIVE_SOURCE_SUFFIXES):
                generated_files.setdefault(tmpl, text)

    return {
        "format": FORMAT,
        "arch": arch,
        "generated_files": generated_files,
        "outside_names": sorted(outside_names),
    }
