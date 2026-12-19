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
"""Tests for scripts/bolt/internal/stage_llvm_bolt.sh, with curl replaced by a stub.

The stub serves a URL by its host: `mirror.good` and https://github.com serve a
complete toolchain, `mirror.bad` fails, `mirror.corrupt` serves bytes that are
not an archive, `mirror.nobolt` serves an archive without bin/llvm-bolt, and
`mirror.flaky` fails its first request and serves a complete toolchain after that.
"""

from __future__ import annotations

import io
import os
import shutil
import subprocess
import tarfile
from pathlib import Path

import pytest

pytestmark = [
    pytest.mark.cpu_only,
    pytest.mark.skipif(shutil.which("xz") is None, reason="tar -xJ needs xz"),
    pytest.mark.skipif(
        shutil.which("llvm-bolt", path="/usr/bin:/bin") is not None,
        reason="an installed llvm-bolt makes the script skip staging",
    ),
]

SCRIPT = (
    Path(__file__).resolve().parents[3] / "scripts" / "bolt" / "internal" / "stage_llvm_bolt.sh"
)
RELEASE = "/llvm/llvm-project/releases/download/llvmorg-99.1.0/LLVM-99.1.0-Linux-"

STUB_CURL = """#!/bin/bash
out=""; retries=""; url="${@: -1}"; args="$*"
while [ $# -gt 0 ]; do
    case "$1" in -o) out="$2"; shift ;; --retry) retries="$2"; shift ;; esac
    shift
done
echo "$retries $url $args" >> "$STUB_LOG"
case "$url" in
    http://mirror.bad/*) exit 22 ;;
    http://mirror.corrupt/*) cp "$STUB_DATA/corrupt.bin" "$out" ;;
    http://mirror.nobolt/*) cp "$STUB_DATA/nobolt.tar.xz" "$out" ;;
    http://mirror.good/*) cp "$STUB_DATA/good.tar.xz" "$out" ;;
    http://mirror.flaky/*)
        [ "$(grep -c ' http://mirror.flaky/' "$STUB_LOG")" -le 1 ] && exit 22
        cp "$STUB_DATA/good.tar.xz" "$out" ;;
    https://github.com/*)
        [ -n "${FAIL_GITHUB:-}" ] && exit 22
        cp "$STUB_DATA/good.tar.xz" "$out" ;;
    *) exit 6 ;;
esac
"""


def _toolchain_archive(path: Path, with_bolt: bool) -> None:
    with tarfile.open(path, "w:xz") as tf:
        member, payload = (
            ("LLVM-x/bin/llvm-bolt", b"#!/bin/sh\n")
            if with_bolt
            else ("LLVM-x/lib/libLLVM.so", b"lib")
        )
        info = tarfile.TarInfo(member)
        info.size = len(payload)
        info.mode = 0o755
        tf.addfile(info, io.BytesIO(payload))


@pytest.fixture
def stage(tmp_path: Path):
    data = tmp_path / "data"
    shim = tmp_path / "shim"
    work = tmp_path / "work"
    for d in (data, shim, work):
        d.mkdir()
    _toolchain_archive(data / "good.tar.xz", with_bolt=True)
    _toolchain_archive(data / "nobolt.tar.xz", with_bolt=False)
    (data / "corrupt.bin").write_bytes(os.urandom(4096))
    curl = shim / "curl"
    curl.write_text(STUB_CURL)
    curl.chmod(0o755)
    log = tmp_path / "curl.log"

    def run(**env: str) -> tuple[int, list[list[str]]]:
        log.write_text("")
        full_env = {
            "HOME": str(tmp_path),
            "PATH": f"{shim}:/usr/bin:/bin",
            "LLVM_BOLT_VERSION": "99.1.0",
            "STUB_LOG": str(log),
            "STUB_DATA": str(data),
            **env,
        }
        result = subprocess.run(
            ["bash", "-c", f". '{SCRIPT}'"],
            cwd=work,
            env=full_env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        calls = [line.split(" ", 2) for line in log.read_text().splitlines()]
        return result.returncode, calls

    return run, work


def _sources(calls: list[list[str]]) -> list[tuple[str, str]]:
    """(retry budget, host part of the URL) per curl call, in order."""
    return [(retries, url.split(RELEASE)[0]) for retries, url, _args in calls]


@pytest.mark.parametrize(
    "mirror, expected",
    [
        ("http://mirror.good", [("3", "http://mirror.good")]),
        ("http://mirror.good/", [("3", "http://mirror.good")]),
        ("http://mirror.bad", [("3", "http://mirror.bad"), ("10", "https://github.com")]),
        ("http://mirror.corrupt", [("3", "http://mirror.corrupt"), ("10", "https://github.com")]),
        ("http://mirror.nobolt", [("3", "http://mirror.nobolt"), ("10", "https://github.com")]),
        ("https://github.com/", [("10", "https://github.com")]),
        ("", [("10", "https://github.com")]),
    ],
)
def test_sources_are_tried_in_order_until_one_yields_llvm_bolt(
    stage, mirror: str, expected: list
) -> None:
    run, work = stage
    rc, calls = run(**({"GITHUB_MIRROR": mirror} if mirror else {}))
    assert rc == 0
    assert _sources(calls) == expected
    assert all("--speed-limit" in args for _retries, _url, args in calls)
    assert os.access(work / ".bolt-llvm" / "bin" / "llvm-bolt", os.X_OK)
    assert not list(work.glob(".bolt-llvm.stage.*"))


def test_every_source_failing_returns_1_and_leaves_nothing(stage) -> None:
    run, work = stage
    rc, calls = run(GITHUB_MIRROR="http://mirror.bad", FAIL_GITHUB="1")
    assert rc == 1
    assert _sources(calls) == [
        ("3", "http://mirror.bad"),
        ("10", "https://github.com"),
        ("7", "http://mirror.bad"),
    ]
    assert not (work / ".bolt-llvm").exists()
    assert not list(work.glob(".bolt-llvm.stage.*"))


def test_mirror_gets_its_remaining_retries_after_github(stage) -> None:
    """A build that reaches only the mirror stages from the mirror's second turn."""
    run, work = stage
    rc, calls = run(GITHUB_MIRROR="http://mirror.flaky", FAIL_GITHUB="1")
    assert rc == 0
    assert _sources(calls) == [
        ("3", "http://mirror.flaky"),
        ("10", "https://github.com"),
        ("7", "http://mirror.flaky"),
    ]
    assert os.access(work / ".bolt-llvm" / "bin" / "llvm-bolt", os.X_OK)
    assert not list(work.glob(".bolt-llvm.stage.*"))


def test_existing_toolchain_is_used_without_downloading(stage) -> None:
    run, work = stage
    bolt = work / ".bolt-llvm" / "bin" / "llvm-bolt"
    bolt.parent.mkdir(parents=True)
    bolt.write_text("#!/bin/sh\n")
    bolt.chmod(0o755)
    rc, calls = run(GITHUB_MIRROR="http://mirror.good")
    assert rc == 0
    assert calls == []


def test_default_directory_without_llvm_bolt_is_replaced(stage) -> None:
    run, work = stage
    stale = work / ".bolt-llvm" / "lib" / "partial"
    stale.parent.mkdir(parents=True)
    stale.write_text("left by an interrupted staging")
    rc, _calls = run(GITHUB_MIRROR="http://mirror.good")
    assert rc == 0
    assert not stale.exists()
    assert os.access(work / ".bolt-llvm" / "bin" / "llvm-bolt", os.X_OK)


def test_directory_named_by_the_caller_is_never_deleted(stage, tmp_path: Path) -> None:
    run, _work = stage
    named = tmp_path / "named"
    keep = named / "unrelated.txt"
    keep.parent.mkdir()
    keep.write_text("not a toolchain")
    rc, _calls = run(GITHUB_MIRROR="http://mirror.good", BOLT_LLVM_STAGE_DIR=str(named))
    assert rc == 1
    assert keep.read_text() == "not a toolchain"
    assert not list(tmp_path.glob("named.stage.*"))
