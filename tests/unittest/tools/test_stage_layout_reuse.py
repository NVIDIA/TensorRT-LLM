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
"""A stage is skipped by name only when a run that passed it recorded the same shard layout."""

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
        "if (reuseByName && !stageLayoutAllowsReuse(key, stageLayoutCounts, recordedStageLayouts, "
        "passedStageRuns))"
    ) in skip
    assert "reuseByName = false" in skip


def test_only_a_run_that_passed_the_stage_can_allow_the_skip():
    body = _between(L0_TEST, "boolean stageLayoutAllowsReuse", "def loadRecordedStageLayouts")
    # A CBTS-narrowed stage is never skipped by name, whatever its recorded count.
    assert "if (cbtsStageConfigs.containsKey(stageName)) {\n        return false" in body
    assert body.index("cbtsStageConfigs.containsKey(stageName)") < body.index(
        "if (current == null)"
    )
    # A stage that belongs to no sharded family keeps skipping by name.
    assert "if (current == null) {\n        return true" in body
    # Unreadable layouts or pass records refuse the skip.
    assert "if (recordedLayouts == null || passedRuns == null) {\n        return false" in body
    # A run that passed the stage must have recorded the current count for it.
    assert "return (passedRuns[stageName] ?: []).any { run ->" in body
    assert "def count = recordedLayouts[run]?.get(stageName)" in body
    assert "count != null && (count as int) == (current as int)" in body


def test_a_pass_is_a_stage_that_ran_and_succeeded_in_this_job():
    body = _between(L0_TEST, "def loadPassedStageRuns", "def recordStageLayout")
    assert "[term: [s_trigger_mr_commit: env.gitlabCommit]]" in body
    assert '[term: [s_stage_type: "TopParallelBranch"]]' in body
    # A reused stage has s_status SKIP, and s_jenkins_status is SUCCESS also for skipped stages.
    assert '[term: [s_status: "SUCCESS"]]' in body
    assert "s_jenkins_status" not in body.split("def query")[1]
    assert "source.s_sub_job_name == JOB_NAME" in body
    assert "stageLayoutRunKey(source.s_job_name, source.s_build_id)" in body
    # A partial result refuses every skip by name.
    assert 'total.relation != "eq"' in body
    assert "(total.value as int) != documents.size()" in body
    assert body.count("return null") == 2


def test_a_record_names_the_run_as_stage_info_does():
    run_id = _between(L0_TEST, "def stageLayoutRunId", "String stageLayoutRunKey")
    assert 'parts.indexOf("llm-artifacts")' in run_id
    assert 'parts.subList(root + 1, parts.size() - 1).join("/"), build: parts.last()' in run_id
    record = _between(L0_TEST, "def recordStageLayout", "def failMaintenanceStage")
    assert "[job: runId.job, build: runId.build, stages: counts]" in record
    assert "${runId.job.replace('/', '_')}-${runId.build}.json" in record
    load = _between(L0_TEST, "def loadRecordedStageLayouts", "def loadPassedStageRuns")
    assert "recorded[stageLayoutRunKey(layout.job, layout.build)] = layout.stages" in load


def test_earlier_layouts_are_read_before_this_run_records_its_own():
    launch = L0_TEST[L0_TEST.index("def stageLayoutCounts = resolveStageSplitCounts") :]
    load = launch.index("loadRecordedStageLayouts(pipeline)")
    passed = launch.index("loadPassedStageRuns(pipeline)")
    record = launch.index("recordStageLayout(pipeline, stageLayoutCounts)")
    assert load < record and passed < record


def test_layout_covers_cbts_narrowed_stages_and_the_final_shard_count():
    body = _between(L0_TEST, "def resolveStageSplitCounts", "// Tells whether stageName may")
    assert "stageKeyForSplit(spec.name, k, splits)" in body
    assert "cbtsStageConfigs.each" in body and "config[3]" in body
    assert "launchedStages.findAll" in body


def test_shard_keys_are_strings():
    # stageLayoutAllowsReuse looks up a String stage name in the counts map. A GString key misses.
    body = _between(L0_TEST, "String stageKeyForSplit(", "\n}\n")
    assert 'return "${stageName}-${k}".toString()' in body
    assert 'return "${stageName}-${k}"\n' not in body
