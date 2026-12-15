# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Vendor metadata must preserve selection for managed source changes."""

import difflib
from pathlib import Path

import pytest
import yaml

__extra_import_path__ = ["~/jenkins/scripts/cbts"]
from cbts.command.main import Selector
from cbts.coverage.tier import coverage_preflight
from cbts.rules.base import PRInputs
from cbts.rules.vendor import VendorRule

pytestmark = pytest.mark.cpu_only

_LOCK = "3rdparty/vendor_sources.lock.yaml"
_PATCH = "3rdparty/vendor_patches/example.patch"
_SOURCE = "src/vendor/nested/kernel.py"


def _vendor_pr(root: Path, scope: str = "", *, include: str = "**/*.py", **updates) -> PRInputs:
    def lock(digit: str, **fields) -> str:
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

    old, new = lock("1"), lock("2", **updates)
    path = root / scope / _LOCK
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(new, encoding="utf-8")
    diff = "".join(difflib.unified_diff(old.splitlines(True), new.splitlines(True)))
    # Jenkins only needs to collect the lock diff. Neither patch nor source is read.
    return PRInputs([scope + p for p in (_LOCK, _PATCH, _SOURCE)], {scope + _LOCK: diff})


def test_vendor_keeps_sources_in_coverage_across_lock_scopes(tmp_path: Path) -> None:
    root = _vendor_pr(tmp_path)
    nested = _vendor_pr(tmp_path, "subproject/", include="nested/kernel.py")
    pr = PRInputs(root.changed_files + nested.changed_files, root.diffs | nested.diffs)
    selector = Selector({})
    decision = selector.run(pr, [VendorRule(tmp_path)])
    assert decision.scope is None
    assert coverage_preflight(pr, selector.pairs, selector.handled) == (
        [_SOURCE, "subproject/" + _SOURCE],
        "",
    )
    pr.changed_files.remove("subproject/" + _SOURCE)
    assert VendorRule(tmp_path).apply(pr) is None


@pytest.mark.parametrize(
    "updates",
    [
        {"commit": "b" * 40},
        {"source": "other"},
        {"destination": "src"},
        {"patch_digest": "sha256:" + "1" * 64},
        {"digest": "invalid"},
    ],
)
def test_vendor_requires_only_digest_changes(tmp_path: Path, updates: dict) -> None:
    assert VendorRule(tmp_path).apply(_vendor_pr(tmp_path, **updates)) is None


def test_vendor_requires_corresponding_patch_and_included_source(tmp_path: Path) -> None:
    rule = VendorRule(tmp_path)
    pr = _vendor_pr(tmp_path, include="*.py")
    assert rule.apply(pr) is None  # A root-only glob excludes nested/kernel.py.
    pr.changed_files[-1] = "src/vendor/kernel.py"
    assert rule.apply(pr) is not None
    pr.changed_files.append("3rdparty/vendor_patches/other.patch")
    assert rule.apply(pr) is None
    pr.changed_files.remove(_PATCH)
    assert rule.apply(pr) is None


def test_vendor_requires_complete_lock_diff(tmp_path: Path) -> None:
    pr = _vendor_pr(tmp_path)
    pr.diffs[_LOCK] = pr.diffs[_LOCK].rstrip().rsplit("\n", 1)[0]
    assert VendorRule(tmp_path).apply(pr) is None
