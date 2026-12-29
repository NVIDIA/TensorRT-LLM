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
"""A stage family's `.test_durations_by_stage` records take precedence when CBTS sizes shards."""

import json

import pytest

__extra_import_path__ = ["~/jenkins/scripts/cbts"]
from cbts.blocks import (
    Block,
    Stage,
    YAMLIndex,
    average_entry_duration,
    compute_stage_split_counts,
    count_runnable_tests,
    durations_for_family,
    estimate_entries_duration,
    family_of_stage,
    load_stage_durations,
)

pytestmark = pytest.mark.cpu_only

ENTRIES = ["unittest/test_fam.py::test_a", "unittest/test_fam.py::test_b"]


@pytest.mark.parametrize(
    "stage,family",
    [
        ("DGX_B200-PyTorch-3", "DGX_B200-PyTorch"),
        ("DGX_B200-PyTorch-3-cbts", "DGX_B200-PyTorch"),
        ("Perf-Post-Merge-2_of_4", "Perf-Post-Merge"),
        ("A10-PyTorch", "A10-PyTorch"),
    ],
)
def test_family_of_stage(stage, family):
    assert family_of_stage(stage) == family


def test_load_stage_durations_ignores_missing_and_malformed(tmp_path):
    assert load_stage_durations(tmp_path / "absent") == {}
    bad = tmp_path / "bad"
    bad.write_text("[1, 2]")
    assert load_stage_durations(bad) == {}
    good = tmp_path / "good"
    good.write_text(json.dumps({"F": {"a": 1, "b": "x"}, "G": "x"}))
    assert load_stage_durations(good) == {"F": {"a": 1.0}}


def test_durations_for_family_overrides_shared_per_test():
    shared = {"a": 1.0, "b": 2.0}
    by_stage = {"F": {"a": 10.0}}
    assert durations_for_family(shared, by_stage, "F") == {"a": 10.0, "b": 2.0}
    assert durations_for_family(shared, by_stage, "other") is shared
    assert durations_for_family(shared, None, "F") is shared


def _sized(stage_durations):
    index = YAMLIndex()
    index.blocks.append(
        Block(yaml_stem="l0_fam", block_index=0, condition={"terms": {}}, tests=list(ENTRIES))
    )
    stage = Stage(
        name="Fam-PyTorch-1",
        yaml_stem="l0_fam",
        cpu_arch="x86",
        split_id=1,
        total_splits=4,
        mako={},
    )
    return compute_stage_split_counts(
        index,
        {stage.name: stage},
        {stage.name},
        {("l0_fam", 0): {e: {e} for e in ENTRIES}},
        {e: 100.0 for e in ENTRIES},
        stage_durations=stage_durations,
    )


def test_cbts_split_sizing_prefers_family_durations():
    assert _sized(None) == {"Fam-PyTorch-1": 1}
    own = {"Fam-PyTorch": {e: 2500.0 for e in ENTRIES}}
    assert _sized(own) == {"Fam-PyTorch-1": 2}
    other = {"Other-PyTorch": {e: 2500.0 for e in ENTRIES}}
    assert _sized(other) == {"Fam-PyTorch-1": 1}


def test_count_runnable_tests():
    durations = {"t.py::a": 1.0, "t.py::b[1]": 1.0, "t.py::b[2]": 1.0, "u.py::c": 1.0}
    # An exact key is one test; a subtree is the node ids recorded under it.
    assert count_runnable_tests(["t.py::a TIMEOUT (90)"], durations) == 1
    assert count_runnable_tests(["t.py::b"], durations) == 2
    # Node ids are deduped across entries.
    assert count_runnable_tests(["t.py::b", "t.py::b[1]"], durations) == 2
    # An entry absent from the durations may stand for any number of tests.
    assert count_runnable_tests(["t.py::a", "new/"], durations) is None
    assert count_runnable_tests(["t.py::b[missing]"], durations) is None
    assert average_entry_duration(["t.py::b[missing]"], durations) == 1.0
    assert estimate_entries_duration(["t.py::b[missing]"], durations, avg=5.0) == (5.0, 1)
