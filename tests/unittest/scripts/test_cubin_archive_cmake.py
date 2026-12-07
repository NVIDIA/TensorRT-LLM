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
"""Builds of a toy project that embeds cubin archives through cpp/cmake/modules/tllm_cubin_archive.cmake.

Each target's archives are extracted by one command; these tests check that the
command runs once per change, keeps paths with `@` and non-ASCII characters intact,
and refuses an archive that no longer holds its cubin.
"""

from __future__ import annotations

import locale
import os
import shutil
import subprocess
import time
from pathlib import Path

import pytest

pytestmark = [
    pytest.mark.cpu_only,
    pytest.mark.skipif(
        shutil.which("cmake") is None
        or shutil.which("ninja") is None
        or not any(shutil.which(cxx) for cxx in ("c++", "g++", "clang++")),
        reason="needs cmake, ninja and a C++ compiler",
    ),
]

MODULES = Path(__file__).resolve().parents[3] / "cpp" / "cmake" / "modules"
STEMS = ("KernelA", "KernelB", "KernelC")
EXTRACTING = "Extracting 3 cubins for cubins"
# CMake opens an archive whose path is not ASCII only under a UTF-8 locale; under the
# C locale it reads standard input instead and extracts nothing.
BUILD_ENV = {**os.environ, "LC_ALL": "C.UTF-8"}


def _has_c_utf8_locale() -> bool:
    current = locale.setlocale(locale.LC_CTYPE)
    try:
        locale.setlocale(locale.LC_CTYPE, "C.UTF-8")
    except locale.Error:
        return False
    finally:
        locale.setlocale(locale.LC_CTYPE, current)
    return True


def _write_archive(archives: Path, stem: str, payload: bytes, member: str | None = None) -> None:
    """Write `<stem>.cubin.tar.zst` holding one file, `<stem>.cubin` unless `member` is given."""
    staging = archives.parent / "staging"
    staging.mkdir(exist_ok=True)
    name = member or f"{stem}.cubin"
    (staging / name).write_bytes(payload)
    subprocess.run(
        ["cmake", "-E", "tar", "cf", str(archives / f"{stem}.cubin.tar.zst"), "--zstd", name],
        cwd=staging,
        env=BUILD_ENV,
        check=True,
        timeout=60,
    )
    (staging / name).unlink()


def _configure(root: Path, archives: Path) -> Path:
    project = root / "project"
    project.mkdir()
    (project / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.24)\n"
        "project(cubin_archive_test LANGUAGES CXX)\n"
        f'list(APPEND CMAKE_MODULE_PATH "{MODULES.as_posix()}")\n'
        "set(TRTLLM_ABI_NAMESPACE _v1)\n"
        'file(WRITE "${CMAKE_BINARY_DIR}/dummy.cpp" "int cubin_archive_test_dummy() { return 0; }\\n")\n'
        'add_library(cubins STATIC "${CMAKE_BINARY_DIR}/dummy.cpp")\n'
        "include(tllm_cubin_archive)\n"
        f'tllm_add_cubin_archive_sources(cubins "{archives.as_posix()}")\n',
        encoding="utf-8",
    )
    build = root / "build"
    subprocess.run(
        ["cmake", "-S", str(project), "-B", str(build), "-G", "Ninja"],
        env=BUILD_ENV,
        check=True,
        capture_output=True,
        timeout=300,
    )
    return build


def _build(build: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["ninja", "-C", str(build)], env=BUILD_ENV, capture_output=True, text=True, timeout=300
    )


def _project_with_archives(root: Path) -> tuple[Path, Path, dict[str, bytes]]:
    archives = root / "archives"
    archives.mkdir(parents=True)
    payloads = {stem: f"{stem} payload".encode() for stem in STEMS}
    for stem, payload in payloads.items():
        _write_archive(archives, stem, payload)
    return archives, _configure(root, archives), payloads


@pytest.mark.parametrize(
    "checkout",
    [
        "user@corp.com/trtllm@wip",
        pytest.param(
            "user@corp.com/trtllm@wip-é",
            marks=pytest.mark.skipif(not _has_c_utf8_locale(), reason="needs the C.UTF-8 locale"),
        ),
    ],
    ids=["at-signs", "at-signs-and-non-ascii"],
)
def test_one_extraction_per_change(tmp_path: Path, checkout: str) -> None:
    archives, build, payloads = _project_with_archives(tmp_path / checkout)

    first = _build(build)
    assert first.returncode == 0, first.stdout + first.stderr
    assert first.stdout.count(EXTRACTING) == 1
    for stem, payload in payloads.items():
        assert (build / "cubins" / f"{stem}.cubin").read_bytes() == payload

    unchanged = _build(build)
    assert unchanged.returncode == 0 and "Extracting" not in unchanged.stdout

    # A newer archive re-extracts its target once, and the next build has nothing to do.
    time.sleep(1.1)
    os.utime(archives / "KernelB.cubin.tar.zst")
    touched = _build(build)
    assert touched.returncode == 0 and touched.stdout.count(EXTRACTING) == 1
    after = _build(build)
    assert after.returncode == 0 and "Extracting" not in after.stdout


def test_archive_without_its_cubin_fails_instead_of_linking_a_stale_copy(tmp_path: Path) -> None:
    archives, build, _payloads = _project_with_archives(tmp_path)
    assert _build(build).returncode == 0
    assert (build / "cubins" / "KernelB.cubin").exists()

    time.sleep(1.1)
    _write_archive(archives, "KernelB", b"renamed", member="Renamed.cubin")
    result = _build(build)
    assert result.returncode != 0
    assert "did not contain KernelB.cubin" in result.stdout + result.stderr
    assert not (build / "cubins" / "KernelB.cubin").exists()
