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
"""Diff-scoped checks for L0 stage coverage, and duplicate or contained test-db entries."""

import difflib
import os
import subprocess
import sys

import pytest

pytestmark = pytest.mark.cpu_only

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))
sys.path.insert(0, os.path.join(REPO_ROOT, "jenkins", "scripts", "cbts"))

import check_l0_test_db as cov  # noqa: E402

_GROOVY = """
x86TestConfigs = [
    "A10-PyTorch-1": ["a10", "l0_demo", 1, 1],
    "DGX_H100-PyTorch-1": ["auto:dgx-h100-x1", "l0_demo", 1, 1],
    "DGX_H100-4_GPUs-PyTorch-1": ["auto:dgx-h100-x4", "l0_demo", 1, 1, 4],
]
"""

_GROOVY_WITH_NEW = _GROOVY.replace(
    "x86TestConfigs = [",
    'x86TestConfigs = [\n    "B300-PyTorch-1": ["auto:dgx-b300-flex", "l0_new", 1, 1],',
)


def _yaml(tests, gpu="'*'", gte=1, lte=1, stage="pre_merge", stem="l0_demo"):
    body = "\n".join(f"  - {test}" for test in tests)
    return f"""version: 0.0.1
{stem}:
- condition:
    ranges:
      system_gpu_count:
        gte: {gte}
        lte: {lte}
    wildcards:
      gpu:
      - {gpu}
    terms:
      stage: {stage}
      backend: pytorch
  tests:
{body}
"""


def _added(base_yamls, head_yamls):
    """Lines each head file adds over its base file, as ``git diff -U0`` reports them."""
    added = {}
    for name, text in head_yamls.items():
        old = base_yamls.get(name, "").splitlines()
        new = text.splitlines()
        lines = set()
        for tag, _i1, _i2, j1, j2 in difflib.SequenceMatcher(
            None, old, new, autojunk=False
        ).get_opcodes():
            if tag in ("insert", "replace"):
                lines.update(range(j1 + 1, j2 + 1))
        if lines:
            added[name] = lines
    return added


def _issues(head_groovy, base_yamls, head_yamls):
    return cov.find_list_issues(head_groovy, head_yamls, _added(base_yamls, head_yamls))


_CPU_GROOVY = """
x86TestConfigs = [
    "CPU-Generic-x86-1": ["cpu", "l0_cpu", 1, 4],
]
"""


def _cpu_yaml(tests, distro="ubuntu*"):
    body = "\n".join(f"  - {test}" for test in tests)
    return f"""version: 0.0.1
l0_cpu:
- condition:
    ranges:
      system_gpu_count:
        gte: 0
        lte: 0
    wildcards:
      linux_distribution_name: {distro}
    terms:
      stage: pre_merge
      backend: generic
      orchestrator: mpi
  tests:
{body}
"""


def test_added_entry_on_a_live_stage_passes():
    base = {"l0_demo.yml": _yaml(["unittest/old.py"])}
    head = {"l0_demo.yml": _yaml(["unittest/old.py", "unittest/new.py"])}
    assert _issues(_GROOVY, base, head) == []


def test_added_cpu_entry_under_ubuntu_is_live():
    base = {"l0_cpu.yml": _cpu_yaml(["unittest/old.py"])}
    head = {"l0_cpu.yml": _cpu_yaml(["unittest/old.py", "unittest/new.py"])}
    assert _issues(_CPU_GROOVY, base, head) == []


def test_added_cpu_entry_under_rhel_is_not_live():
    head = {"l0_cpu.yml": _cpu_yaml(["unittest/new.py"], distro="rhel*")}
    issues = _issues(_CPU_GROOVY, {}, head)
    assert len(issues) == 1
    assert "unittest/new.py" in issues[0]
    assert "no live L0 stage selects" in issues[0]


def test_added_entry_on_a_commented_out_stage_fails():
    groovy = """
x86TestConfigs = [
    // "A10-PyTorch-1": ["a10", "l0_demo", 1, 1],
]
"""
    head = {"l0_demo.yml": _yaml(["unittest/new.py"], gpu="'*a10*'")}
    issues = _issues(groovy, {}, head)
    assert len(issues) == 1
    assert "unittest/new.py" in issues[0]
    assert "no live L0 stage selects" in issues[0]


def test_new_yaml_without_a_stage_fails_and_passes_once_wired():
    head = {"l0_new.yml": _yaml(["unittest/new.py"], stem="l0_new")}
    missing = _issues(_GROOVY, {}, head)
    assert any("no live L0 stage selects" in issue for issue in missing)

    wired = _issues(_GROOVY_WITH_NEW, {}, head)
    assert wired == []


def test_empty_new_yaml_has_no_entry_to_judge():
    head = {"l0_new.yml": "version: 0.0.1\nl0_new: []\n"}
    assert _issues(_GROOVY, {}, head) == []


def test_dropping_or_narrowing_an_existing_entry_is_not_a_liveness_failure():
    # Liveness judges only what the diff adds. Narrowing where an entry runs, a
    # tighter -k filter, and a new --ignore are out of scope.
    base = {"l0_demo.yml": _yaml(["unittest/foo.py", "unittest/keep.py"], gpu="'*'")}
    narrowed_platform = {
        "l0_demo.yml": _yaml(["unittest/foo.py", "unittest/keep.py"], gpu="'*h100*'")
    }
    dropped_entry = {"l0_demo.yml": _yaml(["unittest/keep.py"])}
    tighter_k = {"l0_demo.yml": _yaml(['unittest/foo.py -k "not test_a"', "unittest/keep.py"])}
    ignored = {
        "l0_demo.yml": _yaml(
            ["unittest/foo.py --ignore=unittest/foo.py::test_hidden", "unittest/keep.py"]
        )
    }
    for head in (narrowed_platform, dropped_entry, tighter_k, ignored):
        assert _issues(_GROOVY, base, head) == []


def _two_block_yaml(live_tests, dead_tests):
    """One list with an A10 block (a live stage) and an H200 block (no stage)."""
    out = "version: 0.0.1\nl0_demo:\n"
    for gpu, tests in (("*a10*", live_tests), ("*h200*", dead_tests)):
        body = "".join(f"  - {test}\n" for test in tests)
        out += (
            f"- condition:\n    wildcards:\n      gpu:\n      - '{gpu}'\n"
            f"    terms:\n      stage: pre_merge\n      backend: pytorch\n  tests:\n{body}"
        )
    return out


def test_an_added_entry_on_a_block_no_live_stage_selects_fails():
    """An added line on a dead block fails, however the entry got there.

    A live block that still lists the test does not make the dead listing live, and
    moving the test off its live block is the same failure: the new line is dead.
    """
    base = {"l0_demo.yml": _two_block_yaml(["unittest/x.py"], ["unittest/y.py"])}
    cases = [
        ("unittest/z.py", _two_block_yaml(["unittest/x.py"], ["unittest/y.py", "unittest/z.py"])),
        ("unittest/x.py", _two_block_yaml([], ["unittest/y.py", "unittest/x.py"])),
        ("unittest/x.py", _two_block_yaml(["unittest/x.py"], ["unittest/y.py", "unittest/x.py"])),
    ]
    for entry, head in cases:
        issues = _issues(_GROOVY, base, {"l0_demo.yml": head})
        assert len(issues) == 1
        assert entry in issues[0]
        assert "gpu=['*h200*']" in issues[0]


def test_moving_an_entry_from_a_dead_block_to_a_live_block_passes():
    base = {"l0_demo.yml": _two_block_yaml(["unittest/x.py"], ["unittest/y.py"])}
    head = {"l0_demo.yml": _two_block_yaml(["unittest/x.py", "unittest/y.py"], [])}
    assert _issues(_GROOVY, base, head) == []


def test_editing_a_block_condition_to_one_no_live_stage_selects_fails():
    # No entry line changes, but the edit decides whether every entry of the block runs.
    # The block is reported once, naming each of its entries.
    tests = ["unittest/x.py", "unittest/y.py", "unittest/z.py"]
    base = {"l0_demo.yml": _yaml(tests, gpu="'*a10*'")}
    head = {"l0_demo.yml": _yaml(tests, gpu="'*h200*'")}
    issues = _issues(_GROOVY, base, head)
    assert len(issues) == 1
    assert "had its condition edited" in issues[0]
    assert "holds 3 entries" in issues[0]
    assert all(test in issues[0] for test in tests)


def test_editing_a_block_condition_to_a_live_one_passes():
    base = {"l0_demo.yml": _yaml(["unittest/x.py"], gpu="'*h200*'")}  # dead, already in base
    head = {"l0_demo.yml": _yaml(["unittest/x.py"], gpu="'*a10*'")}
    assert _issues(_GROOVY, base, head) == []


def test_a_comment_added_to_the_tests_does_not_judge_the_block():
    # The block is dead in base too. Only a condition line puts the whole block on trial.
    base = {"l0_demo.yml": _yaml(["unittest/x.py"], gpu="'*h200*'")}
    head_text = base["l0_demo.yml"].replace("  - unittest/x.py\n", "  # note\n  - unittest/x.py\n")
    assert _issues(_GROOVY, base, {"l0_demo.yml": head_text}) == []


def test_a_new_dead_block_is_reported_once_not_per_entry():
    base = {"l0_demo.yml": _yaml(["unittest/a.py"], gpu="'*a10*'")}
    head = {"l0_demo.yml": base["l0_demo.yml"] + _dead_block(["unittest/p.py", "unittest/q.py"])}
    issues = _issues(_GROOVY, base, head)
    assert len(issues) == 1
    assert "unittest/p.py" in issues[0]
    assert "unittest/q.py" in issues[0]


def test_condition_lines_cover_the_condition_and_not_the_tests():
    text = _yaml(["unittest/x.py"], gpu="'*a10*'")
    lines = text.splitlines()
    first = lines.index("- condition:") + 1
    tests_line = lines.index("  tests:") + 1
    assert cov._condition_lines(text) == {("l0_demo", 0): range(first, tests_line)}


def test_inserting_a_block_does_not_make_the_existing_entries_new():
    # Identity is the block's condition, not its position in the list.
    base = {"l0_demo.yml": _two_block_yaml(["unittest/x.py"], ["unittest/y.py"])}
    head_text = base["l0_demo.yml"].replace(
        "l0_demo:\n", "l0_demo:\n- condition:\n    terms:\n      stage: post_merge\n  tests:\n", 1
    )
    assert _issues(_GROOVY, base, {"l0_demo.yml": head_text}) == []


def test_commenting_out_a_stage_is_not_a_liveness_failure_without_a_new_entry():
    head_groovy = _GROOVY.replace(
        '"DGX_H100-4_GPUs-PyTorch-1": ["auto:dgx-h100-x4", "l0_demo", 1, 1, 4],',
        '// "DGX_H100-4_GPUs-PyTorch-1": ["auto:dgx-h100-x4", "l0_demo", 1, 1, 4],',
    )
    yamls = {"l0_demo.yml": _yaml(["unittest/wide.py"], gpu="'*h100*'", gte=4, lte=4)}
    assert _issues(head_groovy, yamls, yamls) == []


def test_existing_unscheduled_entry_is_not_rejected():
    orphan = {"l0_orphan.yml": _yaml(["unittest/old.py"], stem="l0_orphan")}
    head = {
        "l0_orphan.yml": _yaml(["unittest/old.py"], stem="l0_orphan"),
        "l0_demo.yml": _yaml(["unittest/live.py"]),
    }
    assert _issues(_GROOVY, orphan, head) == []


def test_added_lines_parser_counts_only_new_lines():
    diff = """\
diff --git a/tests/a.py b/tests/a.py
+++ b/tests/a.py
@@ -10,0 +11,2 @@
+pytest.skip("x")
+keep
@@ -20 +22 @@
-old
+new
"""
    assert cov._added_lines(diff) == {"tests/a.py": {11, 12, 22}}


_GROOVY_BOTH = """
x86TestConfigs = [
    "A10-PyTorch-1": ["a10", "l0_demo", 1, 1],
    "A10-PyTorch-Post-Merge-1": ["a10", "l0_demo", 1, 1],
    "DGX_H100-4_GPUs-PyTorch-1": ["auto:dgx-h100-x4", "l0_demo", 1, 1, 4],
    "DGX_H100-4_GPUs-PyTorch-Post-Merge-1": ["auto:dgx-h100-x4", "l0_demo", 1, 1, 4],
]
"""


def _pre_post_yaml(
    pre_tests,
    post_tests,
    pre_lte=1,
    post_lte=1,
    post_gte=1,
    pre_gpu="'*a10*'",
    post_gpu="'*a10*'",
):
    def _block(stage, tests, gte, lte, gpu):
        body = "\n".join(f"  - {test}" for test in tests)
        return f"""- condition:
    ranges:
      system_gpu_count:
        gte: {gte}
        lte: {lte}
    wildcards:
      gpu:
      - {gpu}
    terms:
      stage: {stage}
      backend: pytorch
  tests:
{body}
"""

    return (
        "version: 0.0.1\nl0_demo:\n"
        + _block("pre_merge", pre_tests, 1, pre_lte, pre_gpu)
        + _block("post_merge", post_tests, post_gte, post_lte, post_gpu)
    )


def _duplicates(base_yamls, head_yamls, head_groovy=_GROOVY_BOTH):
    return cov.find_duplicate_issues(head_groovy, head_yamls, _added(base_yamls, head_yamls))


def test_same_test_on_pre_and_post_for_the_same_mako_fails():
    head = {"l0_demo.yml": _pre_post_yaml(["unittest/shared.py"], ["unittest/shared.py"])}
    issues = _duplicates({}, head)
    assert len(issues) == 1
    assert "unittest/shared.py" in issues[0]
    assert "A10-PyTorch-1" in issues[0]
    assert "A10-PyTorch-Post-Merge-1" in issues[0]


_GROOVY_RAY = """
x86TestConfigs = [
    "A10-PyTorch-1": ["a10", "l0_demo", 1, 1],
    "A10-PyTorch-Post-Merge-1": ["a10", "l0_demo", 1, 1],
    "A10-PyTorch-Ray-1": ["a10", "l0_demo", 1, 1],
    "A10-PyTorch-Ray-Post-Merge-1": ["a10", "l0_demo", 1, 1],
]
"""


def _orch_yaml(pre_tests, post_tests, pre_orch=None, post_orch=None):
    def _block(stage, tests, orchestrator):
        body = "\n".join(f"  - {test}" for test in tests)
        orch = f"      orchestrator: {orchestrator}\n" if orchestrator else ""
        return f"""- condition:
    ranges:
      system_gpu_count:
        gte: 1
        lte: 1
    wildcards:
      gpu:
      - '*a10*'
    terms:
      stage: {stage}
      backend: pytorch
{orch}  tests:
{body}
"""

    return (
        "version: 0.0.1\nl0_demo:\n"
        + _block("pre_merge", pre_tests, pre_orch)
        + _block("post_merge", post_tests, post_orch)
    )


def test_an_omitted_orchestrator_matches_each_stage_orchestrator():
    # No orchestrator on the block matches the mpi stage and the ray stage, one report each.
    both = {"l0_demo.yml": _orch_yaml(["unittest/shared.py"], ["unittest/shared.py"])}
    issues = _duplicates({}, both, _GROOVY_RAY)
    assert len(issues) == 2
    assert any("orchestrator=mpi" in issue and "A10-PyTorch-Ray" not in issue for issue in issues)
    assert any("orchestrator=ray" in issue for issue in issues)

    # Pinning the post-merge block to mpi leaves the ray pair unmatched. It is not
    # folded into the mpi report.
    mpi_only = {
        "l0_demo.yml": _orch_yaml(["unittest/shared.py"], ["unittest/shared.py"], post_orch="mpi")
    }
    issues = _duplicates({}, mpi_only, _GROOVY_RAY)
    assert len(issues) == 1
    assert "orchestrator=mpi" in issues[0]
    assert "Ray" not in issues[0]


def test_mpi_pre_and_ray_post_are_not_a_duplicate():
    yamls = {
        "l0_demo.yml": _orch_yaml(
            ["unittest/shared.py"], ["unittest/shared.py"], pre_orch="mpi", post_orch="ray"
        )
    }
    assert _duplicates({}, yamls, _GROOVY_RAY) == []


def test_adding_the_post_merge_copy_of_an_existing_test_fails():
    base = {"l0_demo.yml": _pre_post_yaml(["unittest/shared.py"], ["unittest/other.py"])}
    head = {
        "l0_demo.yml": _pre_post_yaml(
            ["unittest/shared.py"], ["unittest/shared.py", "unittest/other.py"]
        )
    }
    issues = _duplicates(base, head)
    assert len(issues) == 1
    assert "unittest/shared.py" in issues[0]
    assert "unittest/other.py" not in issues[0]


def test_new_parametrized_case_is_a_duplicate_even_if_the_function_already_is():
    base = {
        "l0_demo.yml": _pre_post_yaml(
            ["unittest/shared.py::test_a[p1]"],
            ["unittest/shared.py::test_a[p1]", "unittest/shared.py::test_a[p2]"],
        )
    }
    head = {
        "l0_demo.yml": _pre_post_yaml(
            ["unittest/shared.py::test_a[p1]", "unittest/shared.py::test_a[p2]"],
            ["unittest/shared.py::test_a[p1]", "unittest/shared.py::test_a[p2]"],
        )
    }
    issues = _duplicates(base, head)
    assert len(issues) == 1
    assert "test_a[p2]" in issues[0]


def test_different_cases_of_one_function_on_pre_and_post_are_not_a_duplicate():
    base = {
        "l0_demo.yml": _pre_post_yaml(
            ["unittest/shared.py::test_a[p1]"], ["unittest/shared.py::test_a[p1]"]
        )
    }
    head = {
        "l0_demo.yml": _pre_post_yaml(
            ["unittest/shared.py::test_a[p1]", "unittest/shared.py::test_a[p3]"],
            ["unittest/shared.py::test_a[p1]", "unittest/shared.py::test_a[p2]"],
        )
    }
    assert _duplicates(base, head) == []


def test_same_test_on_different_gpu_counts_is_not_a_duplicate():
    head = {
        "l0_demo.yml": _pre_post_yaml(
            ["unittest/shared.py"],
            ["unittest/shared.py"],
            post_gte=4,
            post_lte=4,
            post_gpu="'*h100*'",
        )
    }
    assert _duplicates({}, head) == []


def test_existing_duplicate_stays_allowed_when_the_diff_adds_another_test():
    base = {"l0_demo.yml": _pre_post_yaml(["unittest/shared.py"], ["unittest/shared.py"])}
    head = {
        "l0_demo.yml": _pre_post_yaml(
            ["unittest/shared.py", "unittest/new.py"],
            ["unittest/shared.py"],
        )
    }
    assert _duplicates(base, head) == []


def _h100_block(tests, stage="pre_merge"):
    body = "\n".join(f"  - {test}" for test in tests)
    return f"""- condition:
    ranges:
      system_gpu_count:
        gte: 4
        lte: 4
    wildcards:
      gpu:
      - '*h100*'
    terms:
      stage: {stage}
      backend: pytorch
  tests:
{body}
"""


def test_adding_the_same_entry_on_h100_leaves_an_a10_pre_post_duplicate_alone():
    base = {"l0_demo.yml": _pre_post_yaml(["unittest/shared.py"], ["unittest/shared.py"])}
    head = {"l0_demo.yml": base["l0_demo.yml"] + _h100_block(["unittest/shared.py"])}
    assert _duplicates(base, head) == []


def test_adding_the_same_entry_on_h100_leaves_an_a10_repeat_alone():
    base = _a10_blocks(("pre_merge", ["unittest/a.py", "unittest/a.py"]))
    head = {"l0_demo.yml": base["l0_demo.yml"] + _h100_block(["unittest/a.py"])}
    assert _duplicates(base, head) == []


def test_adding_the_same_entry_on_h100_leaves_an_a10_overlap_alone():
    base = _a10_blocks(("pre_merge", ["unittest/a.py", "unittest/a.py::t"]))
    head = {"l0_demo.yml": base["l0_demo.yml"] + _h100_block(["unittest/a.py"])}
    assert _duplicates(base, head) == []


def _a10_blocks(*blocks):
    """A l0_demo.yml whose blocks are ``(stage, tests)`` pairs, all on a10 x1."""
    out = "version: 0.0.1\nl0_demo:\n"
    for stage, tests in blocks:
        body = "\n".join(f"  - {test}" for test in tests)
        out += f"""- condition:
    ranges:
      system_gpu_count:
        gte: 1
        lte: 1
    wildcards:
      gpu:
      - '*a10*'
    terms:
      stage: {stage}
      backend: pytorch
  tests:
{body}
"""
    return {"l0_demo.yml": out}


def test_entry_listed_twice_in_one_block_fails():
    head = _a10_blocks(("pre_merge", ["unittest/a.py", "unittest/b.py", "unittest/a.py"]))
    issues = _duplicates({}, head)
    assert len(issues) == 1
    assert issues[0].startswith(
        "Duplicate test-db entry found for 'unittest/a.py' in l0_demo.yml, block 0 (2 occurrences):"
    )
    # Lines 15 and 17: one per listing, as the waives.txt duplicate report does.
    assert "  Occurrence 1 at line 15: 'unittest/a.py'" in issues[0]
    assert "  Occurrence 2 at line 17: 'unittest/a.py'" in issues[0]
    assert "unittest/b.py" not in issues[0]


def test_timeout_and_isolation_markers_do_not_hide_a_repeat():
    head = _a10_blocks(
        ("pre_merge", ["unittest/a.py", "unittest/a.py TIMEOUT (60)", "unittest/a.py ISOLATION"])
    )
    issues = _duplicates({}, head)
    assert len(issues) == 1
    assert "(3 occurrences)" in issues[0]
    # Each occurrence keeps the marker it was written with.
    assert "'unittest/a.py TIMEOUT (60)'" in issues[0]
    assert "'unittest/a.py ISOLATION'" in issues[0]
    # The same ``-k`` is one entry whatever the timeout written on one copy.
    same_k = _a10_blocks(
        ("pre_merge", ['unittest/a.py -k "x" TIMEOUT (30)', 'unittest/a.py -k "x"'])
    )
    assert len(_duplicates({}, same_k)) == 1


def test_k_variants_of_one_test_in_one_block_are_not_a_repeat():
    head = _a10_blocks(
        (
            "pre_merge",
            [
                'unittest/a.py::test_x -k "cutlass"',
                'unittest/a.py::test_x -k "trtllm"',
            ],
        )
    )
    assert _duplicates({}, head) == []


def test_same_k_filter_on_pre_and_post_is_a_duplicate():
    head = _a10_blocks(
        ("pre_merge", ['unittest/a.py -k "cutlass"']),
        ("post_merge", ['unittest/a.py -k "cutlass" TIMEOUT (90)']),
    )
    assert len(_duplicates({}, head)) == 1


def test_repeat_already_in_the_base_is_allowed_until_it_grows():
    twice = _a10_blocks(("pre_merge", ["unittest/a.py", "unittest/a.py"]))
    thrice = _a10_blocks(("pre_merge", ["unittest/a.py", "unittest/a.py", "unittest/a.py"]))
    assert _duplicates(twice, twice) == []
    assert len(_duplicates(twice, thrice)) == 1


def test_same_entry_in_two_blocks_of_one_stage_fails():
    head = _a10_blocks(
        ("pre_merge", ["unittest/a.py", "unittest/b.py"]),
        ("pre_merge", ["unittest/a.py"]),
    )
    # Two blocks with one condition are one block, so the repeat is caught in-block.
    issues = _duplicates({}, head)
    assert len(issues) == 1
    assert "(2 occurrences)" in issues[0]


def test_same_entry_in_two_differently_conditioned_blocks_of_one_stage_fails():
    head = {
        "l0_demo.yml": _pre_post_yaml(["unittest/a.py"], [])
        + "- condition:\n    wildcards:\n      gpu:\n      - '*a10*'\n"
        "    terms:\n      stage: pre_merge\n      backend: pytorch\n"
        "  tests:\n  - unittest/a.py\n"
    }
    issues = _duplicates({}, head)
    assert len(issues) == 1
    assert issues[0].startswith("Duplicate test-db entry found for 'unittest/a.py' on blocks")
    assert "(2 occurrences)" in issues[0]
    assert issues[0].count("pre-merge A10-PyTorch-1") == 2
    assert "at line " in issues[0] and "of l0_demo.yml, block " in issues[0]


def _commit_repo(tmp_path):
    """A repo with two commits, so HEAD~1 is a real base."""
    _run_git(tmp_path, "init", "-q")
    (tmp_path / "f.txt").write_text("1\n")
    _run_git(tmp_path, "add", "f.txt")
    _run_git(tmp_path, "commit", "-qm", "first")
    (tmp_path / "f.txt").write_text("2\n")
    _run_git(tmp_path, "commit", "-qam", "second")
    return tmp_path


@pytest.fixture
def clean_env(monkeypatch):
    monkeypatch.delenv("PRE_COMMIT_FROM_REF", raising=False)
    monkeypatch.delenv("PRE_COMMIT_TO_REF", raising=False)
    monkeypatch.delenv("CI", raising=False)
    return monkeypatch


def _run_git(path, *args):
    return subprocess.run(
        ["git", "-c", "user.email=a@b", "-c", "user.name=t", *args],
        cwd=path,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def test_resolve_scope_accepts_commits_and_rejects_unknown_revisions(tmp_path, clean_env):
    repo = _commit_repo(tmp_path)
    assert (cov.resolve_scope(repo, None).base, cov.resolve_scope(repo, None).to_ref) == (
        "HEAD",
        "",
    )
    base = _run_git(repo, "rev-parse", "HEAD~1")
    head = _run_git(repo, "rev-parse", "HEAD")
    scope = cov.resolve_scope(repo, base, to_ref=head)
    assert (scope.base, scope.to_ref) == (base, head)
    with pytest.raises(RuntimeError, match="base no-such-ref does not resolve"):
        cov.resolve_scope(repo, "no-such-ref")
    with pytest.raises(RuntimeError, match="--to-ref no-such-ref does not resolve"):
        cov.resolve_scope(repo, "HEAD~1", to_ref="no-such-ref")


def test_the_hook_runs_on_the_files_the_checks_watch():
    """The one hook runs both checks, so its ``files:`` matches the files they watch."""
    import re

    import yaml

    with open(os.path.join(REPO_ROOT, ".pre-commit-config.yaml")) as f:
        config = yaml.safe_load(f)
    hooks = {hook["id"]: hook for repo in config["repos"] for hook in repo["hooks"]}
    hook = hooks["validate-l0-test-db"]
    assert hook["entry"].split() == [
        "./scripts/check_l0_test_db.py",
        "--liveness",
        "--duplicates",
    ]
    from_config = re.compile(hook["files"])
    probes = [
        "scripts/check_l0_test_db.py",
        "jenkins/L0_Test.groovy",
        "jenkins/scripts/cbts/cbts/blocks.py",
        "jenkins/scripts/cbts/cbts/other.py",
        "tests/integration/test_lists/test-db/l0_a10.yml",
        "tests/integration/test_lists/test-db/l0_a10.yaml",
        "tests/integration/test_lists/test-db/README.md",
        "tests/integration/test_lists/waives.txt",
        "tests/integration/test_lists/qa/llm_function_core.txt",
        "tests/unittest/foo/test_bar.py",
        "tests/integration/defs/conftest.py",
        "tensorrt_llm/foo.py",
        "docs/index.rst",
    ]
    for path in probes:
        assert bool(from_config.search(path)) is bool(cov._LIST_FILES.search(path)), path


def _demo_repo(tmp_path, base_yaml, head_yaml):
    """A repo committing ``base_yaml``, with ``head_yaml`` left in the working tree."""
    _run_git(tmp_path, "init", "-q")
    (tmp_path / "jenkins").mkdir()
    (tmp_path / "jenkins" / "L0_Test.groovy").write_text(_GROOVY)
    test_db = tmp_path / "tests" / "integration" / "test_lists" / "test-db"
    test_db.mkdir(parents=True)
    (test_db / "l0_demo.yml").write_text(base_yaml)
    _run_git(tmp_path, "add", "-A")
    _run_git(tmp_path, "commit", "-qm", "base")
    (test_db / "l0_demo.yml").write_text(head_yaml)
    return tmp_path


def _demo_yaml_path(repo):
    return repo / "tests" / "integration" / "test_lists" / "test-db" / "l0_demo.yml"


def _dead_block(tests):
    """A block on h200, which no stage in ``_GROOVY`` selects."""
    return _yaml(tests, gpu="'*h200*'").split("l0_demo:\n", 1)[1]


def _main(monkeypatch, repo, *argv):
    """Run ``main`` against ``repo``, the way the hook runs against the checkout."""
    monkeypatch.setattr(cov, "_REPO_ROOT", repo)
    return cov.main(list(argv))


def test_liveness_judges_only_the_lines_the_diff_adds(tmp_path, clean_env):
    # A dead entry already in HEAD stays untouched. The one the diff adds is reported.
    base = _yaml(["unittest/a.py"], gpu="'*a10*'") + _dead_block(["unittest/old_dead.py"])
    head = base.replace(
        "  - unittest/old_dead.py\n", "  - unittest/old_dead.py\n  - unittest/new_dead.py\n"
    )
    repo = _demo_repo(tmp_path, base, head)
    issues = cov.collect_list_issues(repo, cov.resolve_scope(repo, None))
    line = head.splitlines().index("  - unittest/new_dead.py") + 1
    assert len(issues) == 1
    assert f"l0_demo.yml:{line}: 'unittest/new_dead.py'" in issues[0]
    assert "old_dead" not in issues[0]


def test_liveness_reads_the_lists_at_to_ref_not_the_working_tree(tmp_path, clean_env):
    base = _yaml(["unittest/a.py"], gpu="'*a10*'")
    head = base + _dead_block(["unittest/dead.py"])
    repo = _demo_repo(tmp_path, base, head)
    _run_git(repo, "commit", "-qam", "the PR")
    _demo_yaml_path(repo).write_text(base)  # an uncommitted edit that undoes the PR
    scope = cov.resolve_scope(repo, "HEAD~1", to_ref="HEAD")
    issues = cov.collect_list_issues(repo, scope)
    assert len(issues) == 1
    assert "unittest/dead.py" in issues[0]


def test_editing_a_condition_so_two_blocks_overlap_is_a_duplicate():
    # No entry line changes: widening the post-merge block onto a10 makes it run the
    # pre-merge block's test on the same mako.
    base = {
        "l0_demo.yml": _pre_post_yaml(
            ["unittest/shared.py"], ["unittest/shared.py"], post_gpu="'*h100*'"
        )
    }
    head = {"l0_demo.yml": _pre_post_yaml(["unittest/shared.py"], ["unittest/shared.py"])}
    assert _duplicates(base, base) == []
    issues = _duplicates(base, head)
    assert len(issues) == 1
    assert "unittest/shared.py" in issues[0]


def test_duplicates_ignore_a_repeat_the_diff_does_not_touch(tmp_path, clean_env):
    base = _yaml(["unittest/a.py", "unittest/a.py"], gpu="'*a10*'")
    head = _yaml(["unittest/a.py", "unittest/a.py", "unittest/b.py"], gpu="'*a10*'")
    repo = _demo_repo(tmp_path, base, head)
    assert cov.collect_duplicate_issues(repo, cov.resolve_scope(repo, None)) == []


def _all_failing_repo(tmp_path):
    base = _yaml(["unittest/a.py"], gpu="'*a10*'")
    head = _yaml(["unittest/a.py", "unittest/b.py", "unittest/b.py"], gpu="'*a10*'")
    return _demo_repo(tmp_path, base, head + _dead_block(["unittest/dead.py"]))


def test_main_judges_nothing_when_the_diff_adds_no_test_db_line(tmp_path, clean_env, capsys):
    repo = _commit_repo(tmp_path)  # f.txt changed, which is no test list
    assert _main(clean_env, repo, "--liveness", "--duplicates", "--from-ref", "HEAD~1") == 0
    out = capsys.readouterr().out
    assert "OK: the l0 test-db block liveness check found no issues in this diff." in out
    assert "OK: the l0 test-db duplicate entry check found no issues in this diff." in out


def test_main_judges_the_range_from_ref_to_ref(tmp_path, clean_env, capsys):
    base = _yaml(["unittest/a.py"], gpu="'*a10*'")
    head = _yaml(["unittest/a.py", "unittest/b.py", "unittest/b.py"], gpu="'*a10*'")
    repo = _demo_repo(tmp_path, base, head)
    _run_git(repo, "commit", "-qam", "the PR")
    # Flags win over the env vars pre-commit exports. A bad env must not override them.
    clean_env.setenv("PRE_COMMIT_FROM_REF", "no-such-ref")
    argv = ["--duplicates", "--from-ref", "HEAD~1", "--to-ref", "HEAD"]
    assert _main(clean_env, repo, *argv) == 1
    captured = capsys.readouterr()
    assert "Scope: lines added from HEAD~1 to HEAD." in captured.out
    assert "'unittest/b.py'" in captured.err
    # With no flags, the same range comes from the env vars.
    clean_env.setenv("PRE_COMMIT_FROM_REF", "HEAD~1")
    clean_env.setenv("PRE_COMMIT_TO_REF", "HEAD")
    assert _main(clean_env, repo, "--duplicates") == 1
    assert "Scope: lines added from HEAD~1 to HEAD." in capsys.readouterr().out


def test_main_without_a_range_judges_the_working_tree_against_head(tmp_path, clean_env, capsys):
    base = _yaml(["unittest/a.py"], gpu="'*a10*'")
    head = _yaml(["unittest/a.py", "unittest/b.py", "unittest/b.py"], gpu="'*a10*'")
    repo = _demo_repo(tmp_path, base, head)
    assert _main(clean_env, repo, "--duplicates") == 1
    assert "Scope: lines added from HEAD to the working tree." in capsys.readouterr().out
    _run_git(repo, "commit", "-qam", "the PR")  # HEAD now holds the change: no diff against it
    assert _main(clean_env, repo, "--duplicates") == 0


def test_main_reports_an_unresolvable_from_ref_as_an_error(tmp_path, clean_env, capsys):
    repo = _commit_repo(tmp_path)
    assert _main(clean_env, repo, "--liveness", "--from-ref", "no-such-ref") == 1
    err = capsys.readouterr().err
    assert "ERROR: l0 test-db check could not run:" in err
    assert "does not resolve" in err


def test_main_reports_the_selected_check_only(tmp_path, clean_env, capsys):
    repo = _all_failing_repo(tmp_path)
    assert _main(clean_env, repo, "--duplicates") == 1
    captured = capsys.readouterr()
    assert "-----------Starting l0 test-db duplicate entry check...-----------" in captured.out
    assert "Found 1 issue(s) in the l0 test-db duplicate entry check:" in captured.err
    assert "'unittest/b.py'" in captured.err
    assert "no live L0 stage selects" not in captured.err
    assert "Skipping" not in captured.out
    assert "please delete the redundant one or combine them first!!!" in captured.err


def test_main_runs_every_named_check(tmp_path, clean_env, capsys):
    """The checks combine: one run reports both the dead block and the duplicate."""
    repo = _all_failing_repo(tmp_path)
    assert _main(clean_env, repo, "--liveness", "--duplicates") == 1
    captured = capsys.readouterr()
    assert captured.out.count("-----------Starting") == 2
    assert "Found 1 issue(s) in the l0 test-db block liveness check:" in captured.err
    assert "no live L0 stage selects" in captured.err
    assert "Found 1 issue(s) in the l0 test-db duplicate entry check:" in captured.err
    assert "'unittest/b.py'" in captured.err


def test_main_with_no_check_named_runs_liveness(tmp_path, clean_env, capsys):
    repo = _all_failing_repo(tmp_path)
    assert _main(clean_env, repo) == 1
    captured = capsys.readouterr()
    assert "-----------Starting l0 test-db block liveness check...-----------" in captured.out
    assert "duplicate check" not in captured.out
    assert "no live L0 stage selects" in captured.err


def test_main_finishes_the_other_checks_when_one_cannot_run(tmp_path, clean_env, capsys):
    def crash(repo, scope):
        raise RuntimeError("git exploded")

    name, _collect, hint = cov._CHECKS["liveness"]
    clean_env.setitem(cov._CHECKS, "liveness", (name, crash, hint))
    repo = _all_failing_repo(tmp_path)
    assert _main(clean_env, repo, "--liveness", "--duplicates") == 1
    err = capsys.readouterr().err
    assert "ERROR: l0 test-db block liveness check could not run: git exploded" in err
    assert "'unittest/b.py'" in err


def test_main_passes_on_a_clean_diff(tmp_path, clean_env, capsys):
    base = _yaml(["unittest/a.py"], gpu="'*a10*'")
    head = _yaml(["unittest/a.py", "unittest/c.py"], gpu="'*a10*'")  # live: a10 has a stage
    repo = _demo_repo(tmp_path, base, head)
    assert _main(clean_env, repo, "--liveness") == 0
    out = capsys.readouterr().out
    assert "Scope: lines added from HEAD to the working tree." in out
    assert "OK: the l0 test-db block liveness check found no issues in this diff." in out


# --- identical and contained entries ------------------------------------------------


def _sel(entry):
    return cov._parse_entry(entry)


@pytest.mark.parametrize(
    ("wide", "narrow"),
    [
        ("unittest/a", "unittest/a/test_x.py"),
        ("unittest/a/", "unittest/a/test_x.py"),
        ("unittest/a/test_x.py", "unittest/a/test_x.py::test_y"),
        ("unittest/a/test_x.py", "unittest/a/test_x.py::TestC::test_y"),
        ("unittest/a/test_x.py::TestC", "unittest/a/test_x.py::TestC::test_y[p]"),
        ("unittest/a/test_x.py::test_y", "unittest/a/test_x.py::test_y[p]"),
        ("unittest/a/test_x.py", 'unittest/a/test_x.py -k "p"'),
        ("unittest/a/test_x.py", "unittest/a/test_x.py -m gpu1"),
        ("unittest/a/test_x.py", 'unittest/a/test_x.py::test_y -k "p" -m gpu1'),
        ("unittest/a/test_x.py::test_y", 'unittest/a/test_x.py::test_y -k "p"'),
        # An ignore on the wide entry leaves out only paths the narrow one does not select.
        ("unittest/a --ignore=unittest/a/sub", "unittest/a/test_x.py"),
        ("unittest/a --ignore=unittest/a/sub", "unittest/a/sub/test_z.py --ignore=unittest/a/sub"),
        ("unittest/a", "unittest/a --ignore=unittest/a/sub"),
        ("unittest/a/test_x.py TIMEOUT (30)", "unittest/a/test_x.py::test_y ISOLATION"),
        ('unittest/a -k "p"', 'unittest/a -k "p" --ignore=unittest/a/sub'),
    ],
)
def test_a_wider_entry_covers_a_narrower_one_and_not_the_reverse(wide, narrow):
    assert cov._covers(_sel(wide), _sel(narrow))
    assert not cov._covers(_sel(narrow), _sel(wide))


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("unittest/a/test_x.py", "unittest/a/test_x.py"),
        ("unittest/a/test_x.py", "unittest/a/test_x.py TIMEOUT (30)"),
        ("unittest/a/test_x.py::t[p]", "unittest/a/test_x.py::t[p] ISOLATION"),
        ("unittest/a", "unittest/a/"),
        ('unittest/a -k "p" -m gpu1', "unittest/a -m gpu1 -k 'p'"),
        ("unittest/a --ignore=x/y --ignore=x/z", "unittest/a --ignore x/z --ignore=x/y"),
        ("unittest/a --foo 1 --bar 2", "unittest/a --bar 2 --foo 1"),
        ("full:A10/unittest/a.py::t", "unittest/a.py::t"),
    ],
)
def test_entries_written_differently_can_be_identical(a, b):
    assert cov._covers(_sel(a), _sel(b))
    assert cov._covers(_sel(b), _sel(a))


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("unittest/a/test_x.py::t[p]", "unittest/a/test_x.py::t[q]"),
        ("unittest/a/test_x.py::t[p]", "unittest/a/test_y.py::t[p]"),
        ("unittest/a/test_x.py", "unittest/b/test_x.py"),
        # ``unittest/a`` is a directory; ``unittest/ab`` is not inside it.
        ("unittest/a", "unittest/ab/test_x.py"),
        ('unittest/a -k "p"', 'unittest/a -k "q"'),
        ('unittest/a -k "p"', 'unittest/a/test_x.py -k "p"'),
        ("unittest/a -m gpu1", "unittest/a -m gpu2"),
        ("unittest/a", "unittest/a --import-mode=importlib"),
        ("unittest/a --foo 1", "unittest/a --foo 2"),
        # The wide entry ignores a path the narrow one selects.
        ("unittest/a --ignore=unittest/a/sub", "unittest/a/sub/test_z.py"),
        ("unittest/a --ignore=unittest/a/sub", "unittest/a/sub"),
    ],
)
def test_unrelated_entries_cover_neither_way(a, b):
    assert not cov._covers(_sel(a), _sel(b))
    assert not cov._covers(_sel(b), _sel(a))


def test_a_param_may_hold_spaces_and_slashes():
    parsed = _sel('unittest/a.py::t[Qwen/Qwen3 8B-fp8] -k "x y" TIMEOUT (30)')
    assert parsed.segments == ("unittest", "a.py", "t")
    assert parsed.params == "[Qwen/Qwen3 8B-fp8]"
    assert parsed.k == "x y"
    assert not parsed.extras


def test_an_entry_that_does_not_parse_matches_only_its_own_text():
    broken = _sel('unittest/a.py -k "unbalanced')
    assert broken.opaque
    assert cov._covers(broken, broken)
    assert not cov._covers(broken, _sel("unittest/a.py"))
    assert not cov._covers(_sel("unittest/a.py"), broken)


def test_an_added_param_when_the_bare_test_is_listed_is_redundant():
    base = _a10_blocks(("pre_merge", ["unittest/a.py::test_x"]))
    head = _a10_blocks(("pre_merge", ["unittest/a.py::test_x", "unittest/a.py::test_x[p]"]))
    issues = _duplicates(base, head)
    assert len(issues) == 1
    assert "'unittest/a.py::test_x[p]' (line 16 of l0_demo.yml) is contained by" in issues[0]
    assert "'unittest/a.py::test_x' (line 15 of l0_demo.yml)" in issues[0]
    assert "gpu=a10" in issues[0]


def test_an_added_bare_test_makes_the_listed_params_redundant_in_one_report():
    base = _a10_blocks(("pre_merge", [f"unittest/a.py::test_x[p{i}]" for i in range(3)]))
    head = _a10_blocks(
        (
            "pre_merge",
            [f"unittest/a.py::test_x[p{i}]" for i in range(3)] + ["unittest/a.py::test_x"],
        )
    )
    issues = _duplicates(base, head)
    assert len(issues) == 1
    assert "contains 3 other entries" in issues[0]
    for i in range(3):
        assert f"'unittest/a.py::test_x[p{i}]'" in issues[0]


def test_one_covered_entry_is_reported_in_the_singular():
    base = _a10_blocks(("pre_merge", ["unittest/a.py::test_x[p]"]))
    head = _a10_blocks(("pre_merge", ["unittest/a.py::test_x[p]", "unittest/a.py::test_x"]))
    [issue] = _duplicates(base, head)
    assert "contains 1 other entry that runs for the same mako, which makes it redundant:" in issue


def test_a_long_list_of_covered_entries_is_cut_short():
    count = cov._MAX_LISTED_ENTRIES + 2
    listed = [f"unittest/a.py::test_x[p{i}]" for i in range(count)]
    base = _a10_blocks(("pre_merge", listed))
    head = _a10_blocks(("pre_merge", [*listed, "unittest/a.py::test_x"]))
    [issue] = _duplicates(base, head)
    assert f"contains {count} other entries" in issue
    assert "and 2 more" in issue


def test_a_file_added_beside_its_directory_is_redundant():
    base = _a10_blocks(("pre_merge", ["unittest/a"]))
    head = _a10_blocks(("pre_merge", ["unittest/a", "unittest/a/test_x.py"]))
    [issue] = _duplicates(base, head)
    assert "'unittest/a/test_x.py'" in issue
    assert "is contained by" in issue


def test_a_pre_merge_entry_contained_only_by_a_post_merge_entry_is_acceptable():
    head = _a10_blocks(
        ("pre_merge", ["unittest/a.py::test_x"]),
        ("post_merge", ["unittest/a.py"]),
    )
    assert _duplicates({}, head) == []


def test_a_pre_merge_entry_contained_on_its_own_stage_is_still_redundant():
    head = _a10_blocks(
        ("pre_merge", ["unittest/a.py::test_x"]),
        ("pre_merge", ["unittest/a.py"]),
        ("post_merge", ["unittest/a.py"]),
    )
    issues = _duplicates({}, head)
    assert any("unittest/a.py::test_x" in issue and "is contained by" in issue for issue in issues)


def test_containment_across_pre_and_post_merge_of_one_mako_is_redundant():
    base = _a10_blocks(("pre_merge", ["unittest/a.py"]), ("post_merge", ["unittest/b.py"]))
    head = _a10_blocks(
        ("pre_merge", ["unittest/a.py"]), ("post_merge", ["unittest/b.py", "unittest/a.py::t"])
    )
    [issue] = _duplicates(base, head)
    assert "'unittest/a.py::t'" in issue
    assert "is contained by 'unittest/a.py'" in issue


def test_containment_on_another_mako_is_not_redundant():
    head = {
        "l0_demo.yml": _pre_post_yaml(
            ["unittest/a.py"],
            ["unittest/a.py::t"],
            post_gte=4,
            post_lte=4,
            post_gpu="'*h100*'",
        )
    }
    assert _duplicates({}, head) == []


def test_narrower_entries_that_filter_differently_are_not_redundant():
    head = _a10_blocks(
        (
            "pre_merge",
            [
                'unittest/a.py -k "p"',
                'unittest/a.py::test_x -k "q"',
                "unittest/a.py::test_y[p]",
                "unittest/a.py::test_y[q]",
                "unittest/a.py --import-mode=importlib",
            ],
        )
    )
    assert _duplicates({}, head) == []


def test_entries_that_select_the_same_tests_are_reported_once():
    head = _a10_blocks(
        ("pre_merge", ['unittest/a.py -k "p" -m gpu1', "unittest/a.py -m gpu1 -k p"])
    )
    [issue] = _duplicates({}, head)
    assert "selects the same tests as" in issue


def test_containment_among_entries_the_diff_does_not_touch_is_not_judged():
    base = _a10_blocks(("pre_merge", ["unittest/a.py", "unittest/a.py::t", "unittest/c.py"]))
    head = _a10_blocks(
        ("pre_merge", ["unittest/a.py", "unittest/a.py::t", "unittest/c.py", "unittest/d.py"])
    )
    assert _duplicates(base, head) == []


def test_a_covering_entry_added_with_its_covered_entry_is_reported_once():
    head = _a10_blocks(("pre_merge", ["unittest/a.py", "unittest/a.py::t"]))
    [issue] = _duplicates({}, head)
    assert "'unittest/a.py::t'" in issue.split(" is contained by ")[0]


def test_a_dead_block_is_left_to_the_liveness_check():
    head = {"l0_demo.yml": _yaml(["unittest/a.py", "unittest/a.py::t"], gpu="'*nowhere*'")}
    assert _duplicates({}, head) == []
