# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only checks for scripts/check_niql_vendor.py on a copy of the vendored NIQL directory."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only
ROOT = Path(__file__).resolve().parents[3]
NIQL = Path("cpp/tensorrt_llm/thop/niql")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    (tmp_path / "scripts").mkdir()
    shutil.copy(ROOT / "scripts/check_niql_vendor.py", tmp_path / "scripts")
    shutil.copytree(ROOT / NIQL, tmp_path / NIQL)
    return tmp_path


def _check(repo: Path) -> subprocess.CompletedProcess:
    command = [sys.executable, str(repo / "scripts/check_niql_vendor.py"), "--root", str(repo)]
    return subprocess.run(command, capture_output=True, text=True, timeout=60)


def test_the_vendored_copy_matches_its_manifest(repo: Path):
    result = _check(repo)
    assert result.returncode == 0, result.stderr


def test_an_edit_without_a_manifest_update_fails(repo: Path):
    source = repo / NIQL / "src/niql_slice.c"
    source.write_bytes(source.read_bytes() + b"/* edited */\n")
    result = _check(repo)
    assert result.returncode == 1
    assert "niql/src/niql_slice.c: differs from its NIQL_VERSION sha256" in result.stderr


def test_an_unlisted_or_missing_file_fails(repo: Path):
    (repo / NIQL / "src/extra.c").write_text("int extra;\n")
    (repo / NIQL / "README.md").unlink()
    result = _check(repo)
    assert result.returncode == 1
    assert "niql/src/extra.c: not listed in NIQL_VERSION" in result.stderr
    assert "niql/README.md: listed in NIQL_VERSION but missing" in result.stderr


def test_a_manifest_without_its_file_list_fails(repo: Path):
    manifest = repo / NIQL / "NIQL_VERSION"
    manifest.write_text(manifest.read_text().split("files:")[0])
    result = _check(repo)
    assert result.returncode == 1
    assert "no files: section" in result.stderr


def test_a_path_listed_twice_fails(repo: Path):
    """A stale sha256 followed by the right one for the same path must not pass."""
    manifest = repo / NIQL / "NIQL_VERSION"
    lines = manifest.read_text().splitlines(keepends=True)
    at = next(i for i, line in enumerate(lines) if line.split()[-1:] == ["README.md"])
    lines.insert(at, f"{'0' * 64}  README.md\n")
    manifest.write_text("".join(lines))
    result = _check(repo)
    assert result.returncode == 1
    assert "README.md is listed twice" in result.stderr
