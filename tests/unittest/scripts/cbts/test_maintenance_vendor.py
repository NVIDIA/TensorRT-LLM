# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Maintenance jobs must stay full-size and vendor changes must preserve code selection."""

import difflib
import json
from pathlib import Path

import pytest
import yaml

__extra_import_path__ = ["~/jenkins/scripts/cbts"]
from cbts.blocks import Stage
from cbts.command.main import Selector
from cbts.coverage.tier import coverage_preflight
from cbts.rules.base import PRInputs
from cbts.rules.maintenance import MaintenanceRule
from cbts.rules.vendor import VendorRule

pytestmark = pytest.mark.cpu_only

_CONFIG = "jenkins/config/maintenance_stages.txt"
_LOCK = "3rdparty/vendor_sources.lock.yaml"
_PATCH = "3rdparty/vendor_patches/example.patch"
_SOURCE = "src/vendor/nested/kernel.py"


def _edit(root: Path, name: str, old: str, new: str) -> str:
    target = root / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(new, encoding="utf-8")
    return "".join(difflib.unified_diff(old.splitlines(True), new.splitlines(True)))


def test_restored_stages_keep_all_shards_and_dynamic_jobs(tmp_path: Path) -> None:
    stages = {
        name: Stage(name, "gpu", "x86", i, 2)
        for i, name in enumerate(("A.1-1", "A.1-2", "AB1-1"), 1)
    }
    diff = _edit(
        tmp_path,
        _CONFIG,
        "Reason: outage\nA.1-*\nX-PackageSanityCheck-PY312\nC-*\n",
        "Reason: partial recovery\nC-*\nD-*\n",
    )
    pr = PRInputs([_CONFIG], {}, raw_diffs={_CONFIG: diff})
    rule = MaintenanceRule(stages, tmp_path)
    result = Selector(stages).run(pr, [rule])
    assert result.scope == "maintenanceonly"
    assert result.affected_stages == {"A.1-1", "A.1-2", "X-PackageSanityCheck-PY312"}
    assert json.loads(result.to_json())["restored_stage_patterns"] == ["A.1-*"]
    assert result.sanity_required and not result.block_filters
    pr.changed_files.append("other.py")
    assert rule.apply(pr) is None


def test_maintenance_pause_keeps_sanity_and_rejects_unverified_diff(tmp_path: Path) -> None:
    diff = _edit(tmp_path, _CONFIG, "# old\n", "Reason: outage\nA-*\n")
    rule = MaintenanceRule({}, tmp_path)
    pr = PRInputs([_CONFIG], {_CONFIG: diff})
    result = Selector({}).run(pr, [rule])
    assert result.scope == "maintenanceonly" and result.sanity_required
    assert not result.affected_stages and not result.restored_stage_patterns
    assert rule.apply(PRInputs([_CONFIG], {})) is None
    assert rule.apply(PRInputs([_CONFIG], {_CONFIG: diff.replace("A-*", "other")})) is None
    invalid = _edit(tmp_path, _CONFIG, "Reason: outage\nA-*\n", "A-*\n")
    assert rule.apply(PRInputs([_CONFIG], {_CONFIG: invalid})) is None


@pytest.fixture
def vendor_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    # Pytest imports tests/unittest/scripts as "scripts", hiding the repository namespace.
    import scripts

    monkeypatch.setattr(
        scripts,
        "__path__",
        [*scripts.__path__, str(Path(__file__).resolve().parents[4] / "scripts")],
    )
    return tmp_path


def _vendor_pr(root: Path, scope: str = "") -> PRInputs:
    from scripts.vendor import manage

    def contents(value: int) -> tuple[str, str, str]:
        source = f"def run():\n    return {value}\n"
        patch = (
            "diff --git a/nested/kernel.py b/nested/kernel.py\n"
            "--- a/nested/kernel.py\n+++ b/nested/kernel.py\n"
            f"@@ -1,2 +1,2 @@\n def run():\n-    return 0\n+    return {value}\n"
        )
        tree = {"nested/kernel.py": manage.FileEntry(source.encode())}
        vendor = {
            "url": "https://example.org/vendor.git",
            "commit": "a" * 40,
            "source": "upstream",
            "destination": "src/vendor",
            "include": ["**/*.py"],
            "patch": _PATCH,
            "patch_digest": manage._patch_digest(patch.encode()),
            "digest": manage._tree_digest(tree),
        }
        lock = yaml.safe_dump({"schema_version": 1, "vendors": {"example": vendor}})
        return lock, patch, source

    diffs = {
        scope + name: _edit(root, scope + name, old, new)
        for name, old, new in zip((_LOCK, _PATCH, _SOURCE), contents(1), contents(2), strict=True)
    }
    return PRInputs(list(diffs), diffs)


def test_vendor_keeps_sources_in_coverage_across_lock_scopes(vendor_root: Path) -> None:
    root = _vendor_pr(vendor_root)
    nested = _vendor_pr(vendor_root, "subproject/")
    pr = PRInputs(root.changed_files + nested.changed_files, root.diffs | nested.diffs)
    selector = Selector({})
    decision = selector.run(pr, [VendorRule(vendor_root)])
    assert decision.scope is None
    assert coverage_preflight(pr, selector.pairs, selector.handled) == (
        [_SOURCE, "subproject/" + _SOURCE],
        "",
    )


@pytest.mark.parametrize("failure", ["revision", "missing", "mismatch", "truncated", "stale"])
def test_vendor_does_not_claim_unverified_updates(vendor_root: Path, failure: str) -> None:
    pr = _vendor_pr(vendor_root)
    if failure == "revision":
        from cbts.rules._helpers import reconstruct_diff_pre_image

        lock = (vendor_root / _LOCK).read_text()
        before = reconstruct_diff_pre_image(lock, pr.diffs[_LOCK])
        assert before is not None
        pr.diffs[_LOCK] = _edit(vendor_root, _LOCK, before, lock.replace("a" * 40, "b" * 40))
    elif failure == "missing":
        pr.changed_files.remove(_SOURCE)
    elif failure == "mismatch":
        (vendor_root / _SOURCE).write_text("different\n")
    elif failure == "truncated":
        pr.diffs[_PATCH] = ""
    else:
        (vendor_root / _PATCH).write_text("invalid patch\n")
    assert VendorRule(vendor_root).apply(pr) is None
