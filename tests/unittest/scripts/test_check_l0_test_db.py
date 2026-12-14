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
from pathlib import Path

import pytest

__extra_import_path__ = ["~/scripts"]
import check_l0_test_db
from cbts.blocks import parse_stage_text, strip_groovy_comments

pytestmark = pytest.mark.cpu_only
_LIST_DIR = Path("tests/integration/test_lists/test-db")
_GROOVY_PATH = Path("jenkins/L0_Test.groovy")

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

    _git(tmp_path, "init", "-q", "-b", "main")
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
            "-c",
            "core.hooksPath=/dev/null",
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
    repo: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    live = _block("unittest/shared.py")
    dead = _block("unittest/legacy_dead.py", distro="rhel*")
    before = live + dead
    after = before + "  - unittest/shared.py\n"
    assert _check(repo, before, after) == 1
    err = capfd.readouterr().err
    assert "'unittest/shared.py' is in a block" in err
    assert "no live L0 stage selects" in err
    assert "unittest/legacy_dead.py" not in err
    assert "Duplicate test-db entry found" not in err


def test_reports_exact_duplicates_and_warns_across_merge_phases(
    repo: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    before = _block("unittest/repeated.py", "unittest/shared.py", "unittest/shared.py")
    after = before + "  - unittest/repeated.py\n" + _block("unittest/shared.py", stage="post_merge")
    assert _check(repo, before, after) == 1
    err = capfd.readouterr().err
    assert "Duplicate test-db entry found for 'unittest/repeated.py' in l0_cpu.yml" in err
    assert "Duplicate test-db entry found for 'unittest/shared.py' in l0_cpu.yml" not in err
    cross_block = err.split(
        "WARNING: Possible duplicate test-db registration found for 'unittest/shared.py' on blocks"
    )[1].split("\n\n")[0]
    assert "(2 occurrences)" in cross_block
    assert cross_block.count("Occurrence ") == 2


def test_staged_snapshot_checks_both_modes_with_external_diff_configured(
    repo: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    _git(repo, "config", "diff.external", "false")
    groovy = repo / "jenkins/L0_Test.groovy"
    groovy.write_text(_GROOVY.replace("CPU-Generic-x86", "A30-Generic-1_GPUs"))
    before = _block("unittest/live.py")
    after = before + "  - unittest/live.py\n" + _block("unittest/dead.py", stage="unused")
    test_db = _edit_list(repo, before, after, "l0_a30.yml")
    _git(repo, "add", str(test_db))

    assert check_l0_test_db.main([]) == 1
    err = capfd.readouterr().err
    assert "Duplicate test-db entry found for 'unittest/live.py'" in err
    assert "'unittest/dead.py'" in err
    assert "no live L0 stage selects" in err


def test_liveness_only_skips_duplicate_check(repo: Path, capfd: pytest.CaptureFixture[str]) -> None:
    before = _block("unittest/live.py")
    after = before + "  - unittest/live.py\n" + _block("unittest/dead.py", distro="rhel*")
    _edit_list(repo, before, after)

    assert check_l0_test_db.main(["--liveness"]) == 1
    captured = capfd.readouterr()
    assert "no live L0 stage selects" in captured.err
    assert "Starting l0 test-db duplicate entry check" not in captured.out
    assert "Duplicate test-db entry found" not in captured.err


def test_committed_range_reads_the_committed_list_with_a_quoted_path(
    repo: Path, capfd: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _git(repo, "config", "core.quotePath", "true")
    before = _block("unittest/live.py")
    dead = before + _block("unittest/committed.py", distro="rhel*")
    test_db = _edit_list(repo, before, dead, "l0_café.yml")
    _git(repo, "commit", "-qam", "Add an unscheduled test")
    test_db.write_text("version: 0.0.1\nl0_cpu:\n" + before + "  - unittest/worktree.py\n")

    monkeypatch.setenv("PRE_COMMIT_FROM_REF", "HEAD~1")
    monkeypatch.setenv("PRE_COMMIT_TO_REF", "HEAD")
    assert check_l0_test_db.main(["--liveness"]) == 1
    err = capfd.readouterr().err
    assert "l0_café.yml:" in err
    assert "'unittest/committed.py'" in err
    assert "unittest/worktree.py" not in err
    scope = check_l0_test_db.resolve_scope(repo, "HEAD~1", "HEAD")
    _git(repo, "commit", "-qam", "Replace with a scheduled test")
    assert scope.to_ref == _git(repo, "rev-parse", "HEAD~1")
    assert len(check_l0_test_db.collect_list_issues(repo, scope)) == 1


def test_reports_an_unknown_range_endpoint(repo: Path, capfd: pytest.CaptureFixture[str]) -> None:
    live = _block("unittest/live.py")
    _edit_list(repo, live, live)
    assert check_l0_test_db.main(["--to-ref", "missing-ref"]) == 1
    assert "--to-ref missing-ref does not resolve" in capfd.readouterr().err


def test_liveness_error_fails_even_without_duplicates(
    repo: Path, capfd: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_to_collect(
        _head: check_l0_test_db._Snapshot, _base: check_l0_test_db._Snapshot
    ) -> list[str]:
        raise RuntimeError("test list could not be read")

    name, _ = check_l0_test_db._CHECKS["liveness"]
    monkeypatch.setitem(check_l0_test_db._CHECKS, "liveness", (name, fail_to_collect))
    before = _block("unittest/live.py")
    _edit_list(repo, before, before + "  - unittest/live.py\n")
    assert check_l0_test_db.main(["--liveness"]) == 1
    assert "liveness check could not run: test list could not be read" in capfd.readouterr().err


def test_empty_placeholder_is_allowed_but_yaml_extension_is_rejected(
    repo: Path, capfd: pytest.CaptureFixture[str]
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
    assert check_l0_test_db.main([]) == 1
    assert "L0 test-db files must use .yml" in capfd.readouterr().err


def test_condition_comment_is_ignored_and_multiline_scalar_edit_is_checked(
    repo: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    before = _block("unittest/legacy.py", distro="rhel*")
    before = before.replace("rhel*", ">-\n        rhel*")
    after = before.replace("    terms:", "    # Keep this block for RHEL.\n    terms:")
    test_db = _edit_list(repo, before, after)
    assert check_l0_test_db.main(["--liveness"]) == 0

    test_db.write_text(test_db.read_text().replace("rhel*", "fedora*"))
    assert check_l0_test_db.main(["--liveness"]) == 1
    assert "no live L0 stage selects" in capfd.readouterr().err


def test_alias_uses_the_added_occurrence_line(
    repo: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    before = _block("&existing unittest/shared.py")
    assert _check(repo, before, before + "  - *existing\n") == 1
    err = capfd.readouterr().err
    assert "Occurrence 1 at line 9 of l0_cpu.yml: 'unittest/shared.py'" in err
    assert "Occurrence 2 at line 10 of l0_cpu.yml: 'unittest/shared.py'" in err


def test_cpu_architecture_is_used_for_liveness_and_duplicate_matching(
    repo: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    before = _block("unittest/shared.py")
    arm_only = _block("unittest/shared.py", stage="post_merge").replace(
        "    terms:\n", "    terms:\n      cpu: aarch64\n"
    )
    assert _check(repo, before, before + arm_only) == 1
    err = capfd.readouterr().err
    assert "no live L0 stage selects" in err
    assert "Duplicate test-db entry found" not in err


def test_runtime_dependent_selection_is_reported(capfd: pytest.CaptureFixture[str]) -> None:
    updated = "version: 0.0.1\nl0_cpu:\n" + _block("unittest/live.py", distro="ubuntu*").replace(
        "    terms:\n", "    terms:\n      cuda_version: '13.0'\n"
    )
    head = check_l0_test_db._Snapshot(_GROOVY, {"l0_cpu.yml": updated})
    assert check_l0_test_db._liveness_issues(head, check_l0_test_db._Snapshot("", {})) == []
    assert "depends on runtime values (cuda_version)" in capfd.readouterr().err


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
    assert check_l0_test_db.find_duplicate_issues(stage_table, files, added) == []


@pytest.mark.parametrize(
    ("first", "second", "warns"),
    [
        ("unittest/a.py -k a", "unittest/a.py -k b", False),
        ("unittest/a.py", "unittest/a.py unittest/b.py", False),
        ("unittest", "unittest/_test_explicit.py", False),
        ("cpp/test_unit.py::test_one", "cpp/test_unit.py::test_one[8]", False),
        (
            "unittest/m3 --ignore-glob=unittest/*/comm",
            "unittest/m3/tp8/comm/sub/test_deep.py --ignore-glob=unittest/*/comm",
            False,
        ),
        (
            "unittest/m3/tp4 --import-mode=importlib --ignore-glob=unittest/m3/**/comm/*",
            "unittest/m3/tp4/comm/test_a.py --import-mode=importlib "
            "--ignore-glob=unittest/m3/**/comm/*",
            False,
        ),
        (
            "unittest/m3/tp4 --ignore-glob=unittest/m3/**/comm/*",
            "unittest/m3/tp4/test_a.py --ignore-glob=unittest/m3/**/comm/*",
            True,
        ),
        (
            "unittest/m3/tp4/comm/test_a.py --ignore-glob=unittest/m3/**/comm/*",
            "unittest/m3/tp4/comm/test_a.py::test_a --ignore-glob=unittest/m3/**/comm/*",
            True,
        ),
        (
            "unittest --ignore=unittest/hidden",
            "unittest/hidden/test_a.py --ignore=unittest/hidden",
            False,
        ),
        ("unittest --ignore=unittest/hidden", "unittest/test_a.py", True),
        ("unittest/a.py", "unittest/a.py -k a", True),
        ("unittest/a.py --pyargs", "unittest/a.py::test_one --pyargs", False),
        ("unittest/a.py", "unittest/a.py SKIP (waived)", False),
        ("unittest/a.py", "full:h100/unittest/a.py", False),
    ],
)
def test_entry_selection(
    first: str, second: str, warns: bool, capfd: pytest.CaptureFixture[str]
) -> None:
    updated = "version: 0.0.1\nl0_cpu:\n" + _block(first, second)
    issues = check_l0_test_db.find_duplicate_issues(
        _GROOVY, {"l0_cpu.yml": updated}, {"l0_cpu.yml": {len(updated.splitlines())}}
    )
    warning = capfd.readouterr().err
    assert issues == []
    if warns:
        assert "WARNING: Possible test-db overlap" in warning
        assert f"'{first}'" in warning
        assert f"'{second}'" in warning
    else:
        assert warning == ""


def test_deleting_a_condition_rechecks_all_entries_in_the_block(
    repo: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    live = _block("unittest/example.py::test_one", "unittest/example.py::test_two")
    dead = _block(
        "unittest/example.py::test_one[param]",
        "unittest/example.py::test_two[param]",
        distro="rhel*",
    )
    before = live + dead
    after = live + dead.replace("    wildcards:\n      linux_distribution_name: rhel*\n", "")
    assert _check(repo, before, after) == 0
    err = capfd.readouterr().err
    assert err.count("WARNING: Possible test-db overlap") == 2
    for case in ("test_one", "test_two"):
        assert f"'unittest/example.py::{case}[param]'" in err
        assert f"Possible test-db overlap: 'unittest/example.py::{case}'" in err


def test_stage_removal_reports_newly_dead_entries(
    repo: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    live = _block("unittest/test_pre.py")
    post = _block("unittest/test_post.py", stage="post_merge")
    _edit_list(repo, live + post, live + post)
    groovy = repo / _GROOVY_PATH
    groovy.write_text(
        _GROOVY.replace(
            '    "CPU-Generic-x86-1": ["cpu", "l0_cpu", 1, 1],',
            '    /*\n    "CPU-Generic-x86-1": ["cpu", "l0_cpu", 1, 1],\n    */',
        )
    )
    assert check_l0_test_db.main(["--liveness"]) == 1
    assert "unittest/test_pre.py" in capfd.readouterr().err


def test_rename_of_live_context_is_reported(repo: Path, capfd: pytest.CaptureFixture[str]) -> None:
    live = _block("unittest/test_pre.py")
    path = _edit_list(repo, live, live)
    path.write_text(path.read_text().replace("l0_cpu:", "l0_renamed:"))
    assert check_l0_test_db.main(["--liveness"]) == 1
    assert "l0_renamed" in capfd.readouterr().err


def test_merge_base_and_worktree_merge(
    repo: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    before = _block("unittest/test_live.py") + _block("unittest/test_dead.py", distro="rhel*")
    path = _edit_list(repo, before, before)
    _git(repo, "branch", "feature")
    path.write_text(path.read_text().replace(before, _block("unittest/test_live.py")))
    _git(repo, "commit", "-qam", "Remove an old unscheduled block")
    _git(repo, "switch", "-q", "feature")
    _git(repo, "commit", "--allow-empty", "-qm", "Feature")
    assert check_l0_test_db.main(["--from-ref", "main"]) == 0

    path.write_text(path.read_text() + "  - unittest/test_new_dead.py\n")
    _git(repo, "commit", "-qam", "Add unscheduled test")
    (repo / ".git" / "MERGE_HEAD").write_text(_git(repo, "rev-parse", "main") + "\n")
    assert check_l0_test_db.main(["--from-ref", "main"]) == 0
    assert "in-progress local merge" in capfd.readouterr().out
    monkeypatch.setenv("PRE_COMMIT_TO_REF", "HEAD")
    assert check_l0_test_db.main(["--from-ref", "main", "--liveness"]) == 1
    assert "unittest/test_new_dead.py" in capfd.readouterr().err


def test_package_sanity_list_is_live_until_direct_call_is_removed(
    repo: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    call = 'runLLMTestlistOnPlatform(pipeline, gpu_type, "l0_sanity_check", config)\n'
    (repo / _GROOVY_PATH).write_text(_GROOVY + call)
    _git(repo, "add", str(_GROOVY_PATH))
    _git(repo, "commit", "-qm", "Base stage table")
    path = repo / _LIST_DIR / "l0_sanity_check.yml"
    path.parent.mkdir(parents=True)
    path.write_text("l0_sanity_check:\n" + _block("unittest/test_sanity.py"))
    assert check_l0_test_db.main(["--liveness"]) == 0
    (repo / _GROOVY_PATH).write_text(_GROOVY + f"/*\n{call}*/\n")
    assert check_l0_test_db.main(["--liveness"]) == 1
    assert "unittest/test_sanity.py" in capfd.readouterr().err


def test_real_stage_table_recognizes_direct_lists_and_sanity_entries() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    groovy = (repo_root / _GROOVY_PATH).read_text()
    stages = parse_stage_text(groovy, include_post_merge=True)
    parsed = {stage.yaml_stem for stage in stages.values()}
    named = set(check_l0_test_db._NAMED_LIST_CALL.findall(strip_groovy_comments(groovy)))
    assert named <= parsed | check_l0_test_db._NAMED_LIST_ARCHES.keys()
    assert check_l0_test_db._NAMED_LIST_ARCHES.keys() <= set(
        check_l0_test_db._NAMED_LIST_CALL.findall(groovy)
    )
    lists = {path.name: path.read_text() for path in (repo_root / _LIST_DIR).glob("l0_*.yml")}
    snapshot = check_l0_test_db._Snapshot(groovy, lists)
    assert {block.yaml_stem for block in snapshot.blocks} <= snapshot.stages_by_context.keys()
    assert any(
        snapshot.matches[check_l0_test_db._location(block)]
        for block in snapshot.blocks
        if block.yaml_stem == "l0_sanity_check"
    )


@pytest.mark.parametrize(
    ("selector", "variant", "expected"),
    [
        ("-m 'post_merge and gpu'", "", False),
        ("-m 'post_merge or gpu'", "", True),
        ("-m 'not post_merge'", "", True),
        ("", "", True),
        ("", "-ModelExpress", False),
        ("", "-OnDemand", False),
    ],
)
def test_post_merge_and_stage_variants(
    selector: str, variant: str, expected: bool, capfd: pytest.CaptureFixture[str]
) -> None:
    groovy = _GROOVY.replace("x86-Post-Merge-1", f"x86{variant}-Post-Merge-1")
    pre = _block("unittest/group")
    post = _block(f"unittest/group/test_a.py {selector}".rstrip(), stage="post_merge")
    head = check_l0_test_db._Snapshot(groovy, {"l0_cpu.yml": "l0_cpu:\n" + pre + post})
    issues = check_l0_test_db._duplicate_issues(head, check_l0_test_db._Snapshot("", {}))
    assert issues == []
    assert ("WARNING: Possible test-db overlap" in capfd.readouterr().err) is expected


def test_editing_a_duplicate_registration_reports_existing_redundancy(
    repo: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    pre = _block("unittest/group", "unittest/group/test_a.py")
    post = _block("unittest/group/test_a.py", stage="post_merge")
    prior = pre + post
    after = prior.replace("stage: pre_merge", "stage: pre_merge # Existing block")
    path = _edit_list(repo, prior, after)
    assert check_l0_test_db.main(["--duplicates"]) == 0

    path.write_text(
        path.read_text().removesuffix("unittest/group/test_a.py\n")
        + "unittest/group/test_a.py TIMEOUT (30)\n"
    )
    assert check_l0_test_db.main(["--duplicates"]) == 0
    err = capfd.readouterr().err
    assert "WARNING: Possible duplicate test-db registration" in err
    assert "(2 occurrences)" in err
    assert "'unittest/group/test_a.py TIMEOUT (30)'" in err

    path.write_text(path.read_text() + "  - unittest/group/test_a.py\n")
    assert check_l0_test_db.main(["--duplicates"]) == 1
    assert "in l0_cpu.yml (2 occurrences)" in capfd.readouterr().err


def test_editing_one_of_two_covering_registrations_reports_its_containment(
    repo: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    before = _block("unittest/group", "unittest", "unittest/group/test_a.py")
    after = before.replace("unittest/group\n", "unittest/group --ignore=unittest/other\n")
    _edit_list(repo, before, after)
    assert check_l0_test_db.main(["--duplicates"]) == 0
    err = capfd.readouterr().err
    assert "'unittest/group/test_a.py'" in err
    assert "WARNING: Possible test-db overlap: 'unittest/group --ignore=unittest/other'" in err


def test_new_covering_entry_groups_results_and_names_physical_file(
    repo: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    prior = _block("unittest/group/test_a.py", "unittest/group/test_b.py")
    _edit_list(repo, prior, prior + "  - unittest/group\n", "l0_multiple_contexts.yml")
    assert check_l0_test_db.main(["--duplicates"]) == 0
    err = capfd.readouterr().err
    assert "l0_multiple_contexts.yml) may cover 2 other registration(s)" in err
    assert "unittest/group/test_a.py" in err
    assert "unittest/group/test_b.py" in err


def test_deletion_only_can_remove_stage_selection(
    repo: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    before = _block("unittest/test_live.py").replace(
        "      linux_distribution_name: ubuntu*\n",
        "      backend:\n      - generic\n      - pytorch\n",
    )
    _edit_list(repo, before, before.replace("      - generic\n", ""))
    assert check_l0_test_db.main(["--liveness"]) == 1
    assert "'unittest/test_live.py' is in a block that no live L0 stage selects" in (
        capfd.readouterr().err
    )


def test_same_stage_cross_block_duplicate_is_confirmed(
    repo: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    before = _block("unittest/shared.py")
    after = before + _block("unittest/shared.py")
    assert _check(repo, before, after) == 1
    err = capfd.readouterr().err
    assert "Duplicate test-db entry found for 'unittest/shared.py' on blocks" in err


def test_gpu_probe_mismatch_is_unconfirmed(repo: Path, capfd: pytest.CaptureFixture[str]) -> None:
    groovy = repo / _GROOVY_PATH
    groovy.write_text(_GROOVY.replace("CPU-Generic-x86", "A30-Generic-x86"))
    after = _block("unittest/test_live.py").replace(
        "linux_distribution_name: ubuntu*", "gpu: '*a100*'"
    )
    _edit_list(repo, "", after)
    assert check_l0_test_db.main(["--liveness"]) == 0
    assert "depends on runtime values (gpu)" in capfd.readouterr().err


def test_unmodeled_jenkins_reference_is_unconfirmed(
    repo: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    groovy = repo / _GROOVY_PATH
    groovy.write_text(
        'dynamicList = "l0_cpu"\nrunLLMTestlistOnPlatform(pipeline, gpu, dynamicList)\n'
    )
    _edit_list(repo, "", _block("unittest/test_live.py"))
    assert check_l0_test_db.main(["--liveness"]) == 0
    assert "Jenkins stage configuration" in capfd.readouterr().err


def test_unrelated_commit_skips_comparison(repo: Path, capfd: pytest.CaptureFixture[str]) -> None:
    _edit_list(repo, "", _block("unittest/test_dead.py", distro="rhel*"))
    unrelated = _git(repo, "commit-tree", "HEAD^{tree}", "-m", "Unrelated root")
    assert check_l0_test_db.main(["--from-ref", unrelated]) == 0
    assert "No merge base" in capfd.readouterr().err


def test_gpu_stage_with_different_runtime_constraints_has_no_confirmed_duplicate(
    repo: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    groovy = repo / _GROOVY_PATH
    groovy.write_text(_GROOVY.replace("CPU-Generic-x86", "A30-Generic-x86"))
    before = _block("unittest/test_a.py").replace(
        "      linux_distribution_name: ubuntu*\n", "      gpu: '*'\n"
    )
    narrow = before.replace("gpu: '*'", "gpu: '*a30*'")
    _edit_list(repo, before, before + narrow)
    assert check_l0_test_db.main(["--duplicates"]) == 0
    assert "Duplicate test-db entry" not in capfd.readouterr().err
