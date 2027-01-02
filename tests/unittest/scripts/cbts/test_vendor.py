# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Vendor metadata must preserve selection for managed source changes."""

import difflib
import runpy
from pathlib import Path

import pytest
import yaml

__extra_import_path__ = ["~/jenkins/scripts/cbts"]
from cbts.blocks import Block, Stage, YAMLIndex
from cbts.command.main import Selector
from cbts.coverage.collection.compact_db import write_leaf_database
from cbts.coverage.selection.touch_db import TouchDB, db_key
from cbts.coverage.tier import CoverageTierResult, apply_coverage_tier, coverage_preflight
from cbts.rules.base import PRInputs, RuleResult
from cbts.rules.vendor import VendorRule, VendorScope, _vendors

pytestmark = pytest.mark.cpu_only

_LOCK = "3rdparty/vendor_sources.lock.yaml"
_PATCH = "3rdparty/vendor_patches/example.patch"
_SOURCE = "src/vendor/nested/kernel.py"


def _vendor_pr(
    root: Path,
    scope: str = "",
    *,
    include: str = "**/*.py",
    old_include: str | None = None,
    **updates: object,
) -> PRInputs:
    def lock(digit: str, **fields: object) -> str:
        entry = {
            "url": "https://example.org/vendor.git",
            "commit": "a" * 40,
            "source": "upstream",
            "destination": "src/vendor",
            "include": [include],
            "patch": _PATCH,
            "patch_digest": "sha256:" + digit * 64,
            "digest": "sha256-tree-v1:" + digit * 64,
            **fields,
        }
        return yaml.safe_dump({"schema_version": 1, "vendors": {"example": entry}})

    old, new = lock("1", include=[old_include or include]), lock("2", **updates)
    path = root / scope / _LOCK
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(new, encoding="utf-8")
    diff = "".join(difflib.unified_diff(old.splitlines(True), new.splitlines(True)))
    # Vendor metadata resolution needs only the lock diff.
    return PRInputs([scope + p for p in (_LOCK, _PATCH, _SOURCE)], {scope + _LOCK: diff})


def test_vendor_digest_edits_do_not_expand_selection_scope(tmp_path: Path) -> None:
    root = _vendor_pr(tmp_path)
    nested = _vendor_pr(tmp_path, "subproject/", include="nested/kernel.py")
    pr = PRInputs(root.changed_files + nested.changed_files, root.diffs | nested.diffs)
    selector = Selector({})
    decision = selector.run(pr, [VendorRule(tmp_path)])
    assert decision.scope is None
    assert coverage_preflight(pr, selector.pairs, selector.handled) == (
        [_SOURCE, "subproject/" + _SOURCE],
        f"coverage tier declined: non-core-Python residual file: {_SOURCE}",
    )
    pr.changed_files.remove("subproject/" + _SOURCE)
    result = VendorRule(tmp_path).apply(pr)
    assert result.vendor_metadata == {"subproject/" + p for p in (_LOCK, _PATCH)}
    assert result.handled_files == {_LOCK, _PATCH}


@pytest.mark.parametrize(
    "updates",
    [
        {"commit": "b" * 40},
        {"source": "other"},
        {"destination": "src"},
        {"patch_digest": "sha256:" + "1" * 64},
        {"url": "https://example.org/other.git"},
        {"branch": "new"},
    ],
)
def test_vendor_selects_whole_tree_for_revision_changes(tmp_path: Path, updates: dict) -> None:
    pr = _vendor_pr(tmp_path, **updates)
    result = VendorRule(tmp_path).apply(pr)
    assert result.vendor_metadata == {_LOCK, _PATCH}
    assert result.vendor_scopes


def test_vendor_requires_corresponding_patch_and_included_source(tmp_path: Path) -> None:
    rule = VendorRule(tmp_path)
    pr = _vendor_pr(tmp_path, include="*.py")
    assert rule.apply(pr).vendor_scopes  # A root-only glob excludes nested/kernel.py.
    pr.changed_files[-1] = "src/vendor/kernel.py"
    assert rule.apply(pr).scope == "noop"
    pr.changed_files.append("3rdparty/vendor_patches/other.patch")
    assert rule.apply(pr) is None
    pr.changed_files.remove(_PATCH)
    assert rule.apply(pr) is None


def test_vendor_requires_complete_lock_diff(tmp_path: Path) -> None:
    pr = _vendor_pr(tmp_path)
    pr.diffs[_LOCK] = pr.diffs[_LOCK].rstrip().rsplit("\n", 1)[0]
    assert VendorRule(tmp_path).apply(pr) is None


@pytest.mark.parametrize(
    "updates",
    [{"digest": "invalid"}, {"destination": "../elsewhere"}, {"patch": "/tmp/example.patch"}],
)
def test_vendor_declines_invalid_mapping(tmp_path: Path, updates: dict) -> None:
    assert VendorRule(tmp_path).apply(_vendor_pr(tmp_path, **updates)) is None


def test_vendor_declines_new_entry_and_duplicate_key(tmp_path: Path) -> None:
    pr = _vendor_pr(tmp_path)
    text = (tmp_path / _LOCK).read_text()
    old = "schema_version: 1\nvendors: {}\n"
    pr.diffs[_LOCK] = "".join(difflib.unified_diff(old.splitlines(True), text.splitlines(True)))
    assert VendorRule(tmp_path).apply(pr) is None
    (tmp_path / _LOCK).write_text("schema_version: 1\n" + text)
    assert VendorRule(tmp_path).apply(PRInputs([_PATCH], {})) is None


def _select(
    tmp_path: Path, pr: PRInputs, touches: dict, *, keep: str = ""
) -> tuple[CoverageTierResult | None, str]:
    rule = VendorRule(tmp_path)
    selector = Selector({})
    assert selector.run(pr, [rule]).scope is None
    assert coverage_preflight(pr, selector.pairs, selector.handled) == (
        sorted(pr.changed_files),
        "",
    )
    name = "H100-4_GPUs-PyTorch-1"
    stage = Stage(name, "l0_h100", "x86", 1, 4)
    index = YAMLIndex()
    index.blocks = [Block(stage.yaml_stem, 0, {}, list(touches))]
    if keep:
        filters = {(stage.yaml_stem, 0): {keep: {keep}}}
        selector.pairs.append((object(), RuleResult(set(), {name}, "testdefonly", "test", filters)))
    # Give each test enough rows to pass the incomplete-capture check.
    common = {("tensorrt_llm/other.py", f"other{i}") for i in range(30)}
    path = tmp_path / "coverage.sqlite"
    rows = {}
    for test, row in touches.items():
        key = db_key(test)
        assert key is not None
        rows[key] = common | {row}
    write_leaf_database(
        path,
        stage=name,
        process_uid="test",
        touches=rows,
        outcomes=dict.fromkeys(rows, "passed"),
    )
    with TouchDB.open(path) as db:
        return apply_coverage_tier(
            pr, selector.pairs, selector.handled, {name: stage}, index, tmp_path, db
        )


@pytest.mark.parametrize("metadata", [[_LOCK], [_PATCH], [_LOCK, _PATCH]])
def test_metadata_alone_selects_import_and_runtime_tests(
    tmp_path: Path, metadata: list[str]
) -> None:
    prefix = "nested/"
    pr = _vendor_pr(tmp_path, prefix, include="pkg/**/kernel.py")
    pr.changed_files = [prefix + p for p in metadata]
    if _LOCK not in metadata:
        pr.diffs.clear()
    result, note = _select(
        tmp_path,
        pr,
        {
            "test_import": ("nested/src/vendor/pkg/kernel.py", "<module>"),
            "test_runtime": ("nested/src/vendor/pkg/sub/kernel.py", "run"),
            "test_other": ("nested/src/vendor/pkg/other.py", "run"),
            "test_root": ("src/vendor/pkg/kernel.py", "run"),
        },
    )
    assert result is not None, note
    assert result.removed == {("l0_h100", 0): {"test_other", "test_root"}}


@pytest.mark.parametrize("new_rows", [True, False])
def test_vendor_unions_moved_sources_with_other_changes(tmp_path: Path, new_rows: bool) -> None:
    pr = _vendor_pr(tmp_path, destination="src/new")
    other = "scripts/consumer.py"
    (tmp_path / _SOURCE).parent.mkdir(parents=True)
    (tmp_path / _SOURCE).write_text("pass\n")
    (tmp_path / other).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / other).write_text("def run():\n    return 2\n")
    pr.changed_files.append(other)
    pr.diffs[other] = "@@ -1,2 +1,2 @@\n def run():\n-    return 1\n+    return 2\n"
    touches = {
        "test_old": (_SOURCE, "run"),
        "test_other": (other, "run"),
        "test_rule": ("src/unrelated.py", "run"),
        "test_safe": ("src/vendor2/module.py", "run"),
    }
    if new_rows:
        touches["test_new"] = ("src/new/unchanged.py", "run")
    result, note = _select(tmp_path, pr, touches, keep="test_rule")
    assert result is not None, note
    assert result.removed == {("l0_h100", 0): {"test_safe"}}


def test_vendor_keeps_static_importers_without_local_rows(tmp_path: Path) -> None:
    pr = _vendor_pr(tmp_path, commit="b" * 40)
    config = "src/vendor/config.py"
    pr.changed_files[-1] = config
    pr.diffs[config] = "@@ -1 +1 @@\n-BLOCK = 16\n+BLOCK = 32\n"
    (tmp_path / config).parent.mkdir(parents=True)
    (tmp_path / config).write_text("BLOCK = 32\n")
    for path, source in {
        "tests/unittest/pkg/test_block.py": "from src.vendor.config import BLOCK\n",
        "tests/integration/defs/ops/test_block.py": "from src.vendor import config as cfg\n",
        "tests/unittest/test_other.py": "from other.vendor.config import BLOCK\n",
    }.items():
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(source)
    unrelated = ("src/other.py", "run")
    ignored = "unittest/pkg --ignore=unittest/pkg/test_block.py"
    result, note = _select(
        tmp_path,
        pr,
        {
            "test_kernel": (_SOURCE, "run"),
            "unittest/pkg": unrelated,
            "unittest/pkg/test_block.py::test_size": unrelated,
            "ops/test_block.py::test_config": unrelated,
            ignored: unrelated,
            "unittest/test_other.py": unrelated,
        },
    )
    assert result is not None, note
    assert result.removed == {("l0_h100", 0): {ignored, "unittest/test_other.py"}}


def test_uncovered_vendor_cannot_borrow_another_tree(tmp_path: Path) -> None:
    _vendor_pr(tmp_path)
    _vendor_pr(tmp_path, "sub/")
    pr = PRInputs([_PATCH, "sub/" + _PATCH], {})
    result, note = _select(tmp_path, pr, {"test_root": (_SOURCE, "run")})
    assert result is None
    assert "no vendor coverage: sub/src/vendor" in note


def test_vendor_combines_old_and_new_include_patterns(tmp_path: Path) -> None:
    pr = _vendor_pr(tmp_path, old_include="*.py", include="nested/*.py")
    (tmp_path / _SOURCE).parent.mkdir(parents=True)
    (tmp_path / _SOURCE).write_text("pass\n")
    result, note = _select(
        tmp_path,
        pr,
        {
            "test_old": ("src/vendor/root.py", "run"),
            "test_new": (_SOURCE, "run"),
            "test_excluded": ("src/vendor/other/kernel.py", "run"),
        },
    )
    assert result is not None, note
    assert result.removed == {("l0_h100", 0): {"test_excluded"}}


def test_vendor_does_not_claim_unrelated_non_python_changes(tmp_path: Path) -> None:
    pr = _vendor_pr(tmp_path, branch="new")
    pr.changed_files.append("src/other.cpp")
    selector = Selector({})
    assert selector.run(pr, [VendorRule(tmp_path)]).scope is None
    _, decline = coverage_preflight(pr, selector.pairs, selector.handled)
    assert "non-Python residual file: src/other.cpp" in decline


@pytest.mark.parametrize(
    "invalid",
    ["schema", "key", "anchor", "alias", "missing_field", "symlink", "duplicate"],
)
def test_malformed_vendor_lock_leaves_patch_unclaimed(
    tmp_path: Path, invalid: str, caplog: pytest.LogCaptureFixture
) -> None:
    _vendor_pr(tmp_path)
    lock = tmp_path / _LOCK
    text = lock.read_text()
    if invalid == "symlink":
        target = lock.rename(tmp_path / "other.yaml")
        lock.symlink_to(target)
    else:
        changes = {
            "schema": text.replace("schema_version: 1", "schema_version: 2"),
            "key": text + "unexpected: true\n",
            "anchor": text.replace("example:", "example: &ref"),
            "alias": text + "  other: *ref\n",
            "missing_field": text.replace("url:", "other:"),
            "duplicate": "schema_version: 1\n" + text,
        }
        lock.write_text(changes[invalid])
    assert VendorRule(tmp_path).apply(PRInputs([_PATCH], {})) is None
    assert "Cannot resolve vendor lock" in caplog.text


def test_missing_managed_module_declines_even_with_coverage(tmp_path: Path) -> None:
    pr = _vendor_pr(tmp_path, commit="b" * 40)
    result, note = _select(tmp_path, pr, {"test_old": (_SOURCE, "run")})
    assert result is None
    assert "no usable diff" in note


def test_vendor_scope_matches_vendor_tool() -> None:
    root = Path(__file__).resolve().parents[4]
    tool = runpy.run_path(str(root / "scripts/vendor/manage.py"))
    lock = root / _LOCK
    entries = _vendors(lock.read_text(encoding="utf-8"))
    vendors = tool["_load_lock"](lock).vendors
    assert entries.keys() == vendors.keys()
    for name, vendor in vendors.items():
        assert VendorScope.from_entry(Path(), entries[name]) == VendorScope(
            vendor.destination, vendor.include
        )

    for pattern in ("sub/**/*.py", "sub/**/kernels/*.py", "**/sub/**/op.py"):
        scope = VendorScope("src", (pattern,))
        for path in (
            "sub/op.py",
            "sub/kernels/op.py",
            "sub/a/b/kernels/op.py",
            "other/sub/op.py",
            "sub/op.cpp",
        ):
            assert scope.matches("src/" + path) == tool["_matches"](path, scope.include)
