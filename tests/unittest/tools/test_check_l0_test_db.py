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
_LIST_DIR = Path("tests/integration/test_lists/test-db")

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


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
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
        text=True,
    ).stdout.strip()


def _block(*entries: str, distro: str = "ubuntu*", stage: str | None = "pre_merge") -> str:
    tests = "".join(f"  - {entry}\n" for entry in entries)
    stage_condition = f"    terms:\n      stage: {stage}\n" if stage is not None else ""
    return f"""\
- condition:
    wildcards:
      linux_distribution_name: {distro}
{stage_condition}  tests:
{tests}"""


def _edit_list(repo: Path, before: str, after: str, name: str = "l0_cpu.yml") -> Path:
    test_db = repo / _LIST_DIR / name
    test_db.parent.mkdir(parents=True)
    header = "version: 0.0.1\nl0_cpu:\n"
    test_db.write_text(header + before)
    _git(repo, "add", "jenkins/L0_Test.groovy", str(test_db))
    _git(repo, "commit", "-qm", "Base test list")
    test_db.write_text(header + after)
    return test_db


def _check(repo: Path, before: str, after: str) -> int:
    _edit_list(repo, before, after)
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
    before = _block("unittest/repeated.py", "unittest/shared.py", "unittest/shared.py")
    after = before + "  - unittest/repeated.py\n" + _block("unittest/shared.py", stage="post_merge")
    assert _check(repo, before, after) == 1
    err = capsys.readouterr().err
    assert "Duplicate test-db entry found for 'unittest/repeated.py' in l0_cpu.yml" in err
    assert "Duplicate test-db entry found for 'unittest/shared.py' in l0_cpu.yml" not in err
    cross_block = err.split("Duplicate test-db entry found for 'unittest/shared.py' on blocks")[1]
    assert "(2 occurrences)" in cross_block
    assert cross_block.count("Occurrence ") == 2


def test_staged_diff_checks_both_modes_with_noprefix(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _git(repo, "config", "diff.noprefix", "true")
    groovy = repo / "jenkins/L0_Test.groovy"
    groovy.write_text(_GROOVY.replace("CPU-Generic-x86", "A30-Generic-1_GPUs"))
    before = _block("unittest/live.py")
    after = before + "  - unittest/live.py\n" + _block("unittest/dead.py", stage="unused")
    test_db = _edit_list(repo, before, after, "l0_a30.yml")
    _git(repo, "add", str(test_db))

    assert check_l0_test_db.main([]) == 1
    err = capsys.readouterr().err
    assert "Duplicate test-db entry found for 'unittest/live.py'" in err
    assert "'unittest/dead.py'" in err
    assert "no live L0 stage selects" in err


def test_liveness_only_skips_duplicate_check(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    before = _block("unittest/live.py")
    after = before + "  - unittest/live.py\n" + _block("unittest/dead.py", distro="rhel*")
    _edit_list(repo, before, after)

    assert check_l0_test_db.main(["--liveness"]) == 1
    captured = capsys.readouterr()
    assert "no live L0 stage selects" in captured.err
    assert "Starting l0 test-db duplicate entry check" not in captured.out
    assert "Duplicate test-db entry found" not in captured.err


def test_committed_range_reads_the_committed_list_with_a_quoted_path(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _git(repo, "config", "core.quotePath", "true")
    before = _block("unittest/live.py")
    dead = before + _block("unittest/committed.py", distro="rhel*")
    test_db = _edit_list(repo, before, dead, "l0_café.yml")
    _git(repo, "commit", "-qam", "Add an unscheduled test")
    test_db.write_text("version: 0.0.1\nl0_cpu:\n" + before + "  - unittest/worktree.py\n")

    args = ["--liveness", "--from-ref", "HEAD~1", "--to-ref", "HEAD"]
    assert check_l0_test_db.main(args) == 1
    err = capsys.readouterr().err
    assert "l0_café.yml:" in err
    assert "'unittest/committed.py'" in err
    assert "unittest/worktree.py" not in err
    scope = check_l0_test_db.resolve_scope(repo, "HEAD~1", "HEAD")
    _git(repo, "commit", "-qam", "Replace with a scheduled test")
    assert scope.to_ref == _git(repo, "rev-parse", "HEAD~1")
    assert len(check_l0_test_db.collect_list_issues(repo, scope)) == 1


def test_reports_an_unknown_range_endpoint(repo: Path, capsys: pytest.CaptureFixture[str]) -> None:
    live = _block("unittest/live.py")
    _edit_list(repo, live, live)
    assert check_l0_test_db.main(["--to-ref", "missing-ref"]) == 1
    assert "--to-ref missing-ref does not resolve" in capsys.readouterr().err


def test_both_checks_get_a_result_when_liveness_errors(
    repo: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_to_collect(repo: Path, scope: check_l0_test_db.Scope) -> list[str]:
        raise RuntimeError("test list could not be read")

    name, _, hint = check_l0_test_db._CHECKS["liveness"]
    monkeypatch.setitem(check_l0_test_db._CHECKS, "liveness", (name, fail_to_collect, hint))
    before = _block("unittest/live.py")
    assert _check(repo, before, before + "  - unittest/live.py\n") == 1
    err = capsys.readouterr().err
    assert "liveness check could not run: test list could not be read" in err
    assert "Duplicate test-db entry found for 'unittest/live.py'" in err


def test_empty_placeholder_is_allowed_but_yaml_extension_is_rejected(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _git(repo, "add", "jenkins/L0_Test.groovy")
    _git(repo, "commit", "-qm", "Base")
    test_db = repo / _LIST_DIR / "l0_new.yml"
    test_db.parent.mkdir(parents=True)
    test_db.write_text("version: 0.0.1\nl0_new: []\n")
    _git(repo, "add", str(test_db))
    assert check_l0_test_db.main(["--liveness"]) == 0

    unsupported = test_db.with_suffix(".yaml")
    unsupported.touch()
    _git(repo, "add", str(unsupported))
    assert check_l0_test_db.main([]) == 1
    assert "L0 test-db files must use .yml" in capsys.readouterr().err


def test_condition_comment_is_ignored_and_multiline_scalar_edit_is_checked(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    before = _block("unittest/legacy.py", distro="rhel*")
    before = before.replace("rhel*", ">-\n        rhel*")
    after = before.replace("    terms:", "    # Keep this block for RHEL.\n    terms:")
    test_db = _edit_list(repo, before, after)
    assert check_l0_test_db.main(["--liveness"]) == 0

    test_db.write_text(test_db.read_text().replace("rhel*", "fedora*"))
    assert check_l0_test_db.main(["--liveness"]) == 1
    assert "had its condition edited" in capsys.readouterr().err


def test_alias_uses_the_added_occurrence_line(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    before = _block("&existing unittest/shared.py")
    assert _check(repo, before, before + "  - *existing\n") == 1
    err = capsys.readouterr().err
    assert "Occurrence 1 at line 9: 'unittest/shared.py'" in err
    assert "Occurrence 2 at line 10: 'unittest/shared.py'" in err


def test_cpu_architecture_is_used_for_liveness_and_duplicate_matching(
    repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    before = _block("unittest/shared.py")
    arm_only = _block("unittest/shared.py", stage="post_merge").replace(
        "    terms:\n", "    terms:\n      cpu: aarch64\n"
    )
    assert _check(repo, before, before + arm_only) == 1
    err = capsys.readouterr().err
    assert "no live L0 stage selects" in err
    assert "Duplicate test-db entry found" not in err


def test_runtime_dependent_selection_is_reported(capsys: pytest.CaptureFixture[str]) -> None:
    updated = "version: 0.0.1\nl0_cpu:\n" + _block("unittest/live.py", distro="ubuntu*").replace(
        "    terms:\n", "    terms:\n      cuda_version: '13.0'\n"
    )
    added = {"l0_cpu.yml": {len(updated.splitlines())}}
    assert check_l0_test_db.find_list_issues(_GROOVY, {"l0_cpu.yml": updated}, added) == []
    assert "depends on runtime values (cuda_version)" in capsys.readouterr().err


def test_different_backends_do_not_make_a_duplicate() -> None:
    pre = _block("unittest/shared.py").replace("    terms:\n", "    terms:\n      backend: cpp\n")
    post = _block("unittest/shared.py", stage="post_merge").replace(
        "    terms:\n", "    terms:\n      backend: pytorch\n"
    )
    stage_table = _GROOVY.replace("CPU-Generic-x86-1", "CPU-CPP-x86-1").replace(
        "CPU-Generic-x86-Post-Merge-1", "CPU-PyTorch-x86-Post-Merge-1"
    )
    updated = "version: 0.0.1\nl0_cpu:\n" + pre + post
    files = {"l0_cpu.yml": updated}
    added = {"l0_cpu.yml": {len(updated.splitlines())}}
    assert check_l0_test_db.find_list_issues(stage_table, files, added) == []
    assert check_l0_test_db.find_duplicate_issues(stage_table, files, added) == []


@pytest.mark.parametrize(
    ("first", "second", "redundant"),
    [
        ("unittest/a.py -k a", "unittest/a.py -k b", False),
        ("unittest/a.py", "unittest/a.py unittest/b.py", False),
        (
            "unittest/a.py unittest/b --ignore=unittest/b/hidden",
            "unittest/a.py unittest/b",
            False,
        ),
        (
            "unittest --ignore=unittest/hidden",
            "unittest/hidden/test_a.py --ignore=unittest/hidden",
            False,
        ),
        ("unittest --ignore=unittest/hidden", "unittest/test_a.py", True),
        ("unittest/a.py", "unittest/a.py -k a", True),
    ],
)
def test_entry_selection(first: str, second: str, redundant: bool) -> None:
    updated = "version: 0.0.1\nl0_cpu:\n" + _block(first, second)
    issues = check_l0_test_db.find_duplicate_issues(
        _GROOVY, {"l0_cpu.yml": updated}, {"l0_cpu.yml": {len(updated.splitlines())}}
    )
    assert bool(issues) is redundant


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
