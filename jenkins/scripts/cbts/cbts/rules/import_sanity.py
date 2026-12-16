# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Use the existing package sanity suite for import/definition edits."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from cbts.coverage.selection.pytest_change_analysis import is_pytest_module
from cbts.coverage.selection.python_change_analysis import (
    analyze_execution_phases,
    analyze_python_changes,
)

from ._helpers import (
    iter_diff_deleted_post_lines,
    iter_diff_post_line_numbers,
    reconstruct_diff_pre_image,
)
from .base import PRInputs, Rule, RuleResult


class ImportSanityRule(Rule):
    """Classify import edits and leave runtime changes for coverage selection."""

    name = "import_sanity"
    needs_diff_for = ("**/*.py",)

    def __init__(self, repo_root: Path) -> None:
        self.repo_root = repo_root

    def apply(self, pr: PRInputs) -> RuleResult | None:
        files: set[str] = set()
        handled: set[str] = set()
        coverage: set[str] = set()
        raw = pr.raw_diffs or pr.diffs
        counts = Counter(raw.values())
        for path in pr.changed_files:
            diff = raw.get(path)
            if (
                not path.startswith("tensorrt_llm/")
                or not path.endswith(".py")
                or not diff
                or counts[diff] != 1
            ):
                continue
            try:
                source = (self.repo_root / path).read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            previous = reconstruct_diff_pre_image(source, diff)
            if is_pytest_module(path, source) or (previous and is_pytest_module(path, previous)):
                continue
            phases = analyze_execution_phases(source, previous)
            if phases.limitation:
                return RuleResult(
                    set(), set(), None, f"import phase unknown: {path}: {phases.limitation}"
                )
            if phases.import_qualnames:
                selection_diff = pr.diffs.get(path, diff)
                facts = analyze_python_changes(
                    source,
                    iter_diff_post_line_numbers(selection_diff),
                    iter_diff_deleted_post_lines(selection_diff),
                    pre_source=previous,
                )
                if facts.limitation or phases.changed_signature:
                    files.add(path)
                    if not phases.runtime_qualnames:
                        handled.add(path)
                else:
                    coverage.add(path)
        if not files and not coverage:
            return None

        # PackageSanityCheck already runs l0_sanity_check.yml. Its existing
        # sanity_required gate retains the full suite without per-test filters.
        return RuleResult(
            handled_files=handled,
            affected_stages=set(),
            scope="importsanityonly",
            reason="bounded imports retain AST/coverage selection; unresolved imports use l0_sanity_check",
            import_sanity_files=files,
            import_coverage_files=coverage,
            sanity_relevant=bool(files),
            perfsanity_relevant=False,
        )
