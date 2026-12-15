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
"""Select restored Jenkins stages at their original full size."""

from __future__ import annotations

import re
from pathlib import Path

from cbts.blocks import Stage

from ._helpers import iter_diff_changes, reconstruct_diff_pre_image
from .base import PRInputs, Rule, RuleResult

_CONFIG = "jenkins/config/maintenance_stages.txt"


class MaintenanceRule(Rule):
    """Apply only to isolated maintenance edits so no other rule can trim a restored job."""

    name = "maintenance"
    needs_diff_for = (_CONFIG,)
    handles_docstrings = True

    def __init__(self, stages: dict[str, Stage], repo_root: Path) -> None:
        self._stages = stages
        self._config = repo_root / _CONFIG

    def apply(self, pr: PRInputs) -> RuleResult | None:
        if set(pr.changed_files) != {_CONFIG}:
            return None

        diff = (pr.raw_diffs or pr.diffs).get(_CONFIG, "")
        try:
            from jenkins.scripts.mergeWaiveList import parse_maintenance_config

            after = self._config.read_text(encoding="utf-8")
            before = reconstruct_diff_pre_image(after, diff)
            if before is None:
                return None
            parse_maintenance_config(after)
            previous = parse_maintenance_config(before)
        except (ImportError, OSError, ValueError):
            return None

        # Mirror merge_maintenance_config: Jenkins applies the diff against target
        # HEAD, so an unchanged duplicate in the PR file cannot cancel a removal.
        removed = {line.strip() for sign, line in iter_diff_changes(diff) if sign == "-"}
        added = {line.strip() for sign, line in iter_diff_changes(diff) if sign == "+"}
        restored = {p.strip() for p in previous["patterns"]} & (removed - added)
        # The YAML inventory omits dynamically constructed jobs. Pass wildcards
        # through to Jenkins as well as expanding them for static case counts.
        stages = {p for p in restored if "*" not in p}
        patterns = restored - stages
        for pattern in patterns:
            match = re.compile(".*".join(re.escape(part) for part in pattern.split("*")))
            stages.update(stage for stage in self._stages if match.fullmatch(stage))

        return RuleResult(
            handled_files={_CONFIG},
            affected_stages=stages,
            restored_stage_patterns=patterns,
            scope="maintenanceonly",
            reason=f"maintenance: restore {sorted(restored)} and retain package sanity",
            perfsanity_relevant=False,
        )
