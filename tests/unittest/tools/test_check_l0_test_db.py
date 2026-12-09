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
"""Validate L0 test-db liveness and duplicate checks against a Git diff."""

import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))

import check_l0_test_db  # noqa: E402

pytestmark = pytest.mark.cpu_only

_GROOVY = """\
x86TestConfigs = [
    "CPU-Generic-x86-1": ["cpu", "l0_cpu", 1, 1],
    "CPU-Generic-x86-Post-Merge-1": ["cpu", "l0_cpu", 1, 1],
]
"""


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(check_l0_test_db, "_REPO_ROOT", tmp_path)
    monkeypatch.delenv("PRE_COMMIT_FROM_REF", raising=False)
    monkeypatch.delenv("PRE_COMMIT_TO_REF", raising=False)

    _git(tmp_path, "init", "-q")
    groovy = tmp_path / "jenkins" / "L0_Test.groovy"
    groovy.parent.mkdir()
    groovy.write_text(_GROOVY)
    return tmp_path


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=L0 Test DB",
            "-c",
            "user.email=l0-test-db@example.invalid",
            "-c",
            "commit.gpgSign=false",
            *args,
        ],
        cwd=repo,
        check=True,
        capture_output=True,
    )


def _block(*entries: str, distro: str = "ubuntu*", stage: str | None = "pre_merge") -> str:
    tests = "".join(f"  - {entry}\n" for entry in entries)
    stage_condition = f"    terms:\n      stage: {stage}\n" if stage is not None else ""
    return f"""\
- condition:
    wildcards:
      linux_distribution_name: {distro}
{stage_condition}  tests:
{tests}"""


def _check(repo: Path, before: str, after: str) -> int:
    test_db = repo / "tests/integration/test_lists/test-db/l0_cpu.yml"
    test_db.parent.mkdir(parents=True)
    header = "version: 0.0.1\nl0_cpu:\n"
    test_db.write_text(header + before)
    _git(repo, "add", "jenkins/L0_Test.groovy", str(test_db))
    _git(repo, "commit", "-qm", "Base test list")
    test_db.write_text(header + after)
    return check_l0_test_db.main([])


def test_accepts_a_live_entry_and_ignores_unchanged_issues(repo: Path) -> None:
    live = _block("unittest/legacy_repeat.py", "unittest/legacy_repeat.py", stage=None)
    dead = _block("unittest/legacy_dead.py", distro="rhel*")
    before = live + dead
    after = live + "  - unittest/new.py\n" + dead
    assert _check(repo, before, after) == 0


def test_reports_an_added_entry_in_a_dead_block(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    live = _block("unittest/shared.py")
    dead = _block("unittest/legacy_dead.py", distro="rhel*")
    before = live + dead
    after = before + "  - unittest/shared.py\n"
    assert _check(repo, before, after) == 1
    err = capsys.readouterr().err
    assert "'unittest/shared.py' is in a block" in err
    assert "no live L0 stage selects" in err
    assert "unittest/legacy_dead.py" not in err
    assert "Duplicate test-db entry found" not in err


def test_reports_exact_duplicates_within_and_across_blocks(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    before = _block("unittest/repeated.py", "unittest/shared.py", stage=None)
    after = before + "  - unittest/repeated.py\n" + _block("unittest/shared.py", stage="post_merge")
    assert _check(repo, before, after) == 1
    err = capsys.readouterr().err
    assert "Duplicate test-db entry found for 'unittest/repeated.py' in l0_cpu.yml" in err
    cross_block = err.split("Duplicate test-db entry found for 'unittest/shared.py' on blocks")[1]
    assert "(2 occurrences)" in cross_block
    assert cross_block.count("Occurrence ") == 2


def test_deleting_a_condition_rechecks_all_entries_in_the_block(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    live = _block("unittest/example.py::test_one", "unittest/example.py::test_two")
    dead = _block(
        "unittest/example.py::test_one[param]",
        "unittest/example.py::test_two[param]",
        distro="rhel*",
    )
    before = live + dead
    after = live + dead.replace("    wildcards:\n      linux_distribution_name: rhel*\n", "")
    assert _check(repo, before, after) == 1
    err = capsys.readouterr().err
    for case in ("test_one", "test_two"):
        assert f"'unittest/example.py::{case}[param]'" in err
        assert f"is contained by 'unittest/example.py::{case}'" in err
