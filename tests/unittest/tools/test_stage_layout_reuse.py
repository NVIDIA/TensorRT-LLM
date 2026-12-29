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
"""A stage that an earlier run passed is skipped by name only with the same shard layout."""

from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only

L0_TEST = (Path(__file__).resolve().parents[3] / "jenkins" / "L0_Test.groovy").read_text()


def _between(source: str, start: str, end: str) -> str:
    begin = source.index(start)
    return source[begin : source.index(end, begin + len(start))]


def test_name_based_skip_needs_the_recorded_layout_to_match():
    skip = _between(L0_TEST, "def reuseByName = key in", 'stage("Skip - Reused")')
    assert (
        "if (reuseByName && !stageLayoutAllowsReuse(key, stageLayoutCounts, recordedStageLayouts))"
        in skip
    )
    assert "reuseByName = false" in skip


def test_layout_check_refuses_unreadable_or_missing_records():
    body = _between(L0_TEST, "boolean stageLayoutAllowsReuse", "def loadRecordedStageLayouts")
    # A CBTS-narrowed stage is never skipped by name, whatever its recorded count.
    assert "if (cbtsStageConfigs.containsKey(stageName)) {\n        return false" in body
    assert body.index("cbtsStageConfigs.containsKey(stageName)") < body.index(
        "if (current == null)"
    )
    # A stage that belongs to no sharded family keeps skipping by name.
    assert "if (current == null) {\n        return true" in body
    # An unreadable or absent record, or any earlier run with another count, refuses the skip.
    assert "recordedCounts == null ? null" in body
    assert (
        "return recorded != null && !recorded.isEmpty() && "
        "recorded.every { (it as int) == (current as int) }"
    ) in body


def test_earlier_layouts_are_read_before_this_run_records_its_own():
    launch = L0_TEST[L0_TEST.index("def stageLayoutCounts = resolveStageSplitCounts") :]
    load = launch.index("loadRecordedStageLayouts(pipeline)")
    record = launch.index("recordStageLayout(pipeline, stageLayoutCounts)")
    assert load < record


def test_layout_covers_cbts_narrowed_stages_and_the_final_shard_count():
    body = _between(L0_TEST, "def resolveStageSplitCounts", "// Tells whether stageName may")
    assert "stageKeyForSplit(spec.name, k, splits)" in body
    assert "cbtsStageConfigs.each" in body and "config[3]" in body
    assert "launchedStages.findAll" in body
