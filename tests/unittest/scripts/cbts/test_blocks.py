#!/usr/bin/env python3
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
"""Tests for CBTS test-db loading and narrowed test-db writing when a file holds several contexts."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

__extra_import_path__ = ["~/jenkins/scripts/cbts"]
from cbts.blocks import (
    Block,
    Stage,
    YAMLIndex,
    block_matches_stage,
    parse_stages,
    write_filtered_test_db,
)
from cbts.command.report_decision import _stage_group
from cbts.coverage.selection.touch_db import stage_family
from cbts.coverage.tier import write_coverage_test_db
from cbts.rules.base import PRInputs
from cbts.rules.waives import WAIVES_FILE, WaivesRule

pytestmark = pytest.mark.cpu_only

_CONDITION = {"terms": {"stage": "post_merge", "backend": "pytorch"}}


@pytest.mark.parametrize("include_post_merge", [False, True])
@pytest.mark.parametrize("suffix", ["", "-{split}_of_8"])
def test_parse_generated_stages(tmp_path: Path, include_post_merge: bool, suffix: str) -> None:
    """Three splits in an eight-build cycle create only three SBSA stages."""
    config = tmp_path / "test_stage_configs.json"
    config.write_text(
        json.dumps(
            {
                "configs": [
                    {
                        "name": f"GB300-12_GPUs-PerfSanity-Post-Merge{suffix}",
                        "arch": "SBSA",
                        "slurm": True,
                        "platform": "auto:gb300-flex",
                        "testDB": "perf_context",
                        "splits": 3,
                        "gpuCount": 12,
                        "nodeCount": 3,
                    }
                ]
            }
        )
    )
    stages = parse_stages(config, include_post_merge=include_post_merge)
    assert list(stages) == (
        [
            f"GB300-12_GPUs-PerfSanity-Post-Merge-{k}" + ("_of_8" if suffix else "")
            for k in range(1, 4)
        ]
        if include_post_merge
        else []
    )
    assert all(stage.cpu_arch == "sbsa" and stage.total_splits == 3 for stage in stages.values())
    assert [stage.split_id for stage in stages.values()] == (
        [1, 2, 3] if include_post_merge else []
    )


def test_a_cpu_condition_matches_only_stages_of_that_architecture(tmp_path: Path) -> None:
    """A `cpu: x86_64` block of a list both CPU stage families render matches only the x86 stage.

    Matching it to the Arm stage would give that stage a narrowed list that renders no test.
    """
    config = tmp_path / "test_stage_configs.json"
    config.write_text(
        json.dumps(
            {
                "configs": [
                    {"name": "CPU-Generic-x86", "arch": "x86", "testDB": "l0_cpu", "splits": 1},
                    {"name": "CPU-Generic-arm", "arch": "SBSA", "testDB": "l0_cpu", "splits": 1},
                ]
            }
        )
    )
    stages = parse_stages(config)
    condition = {
        "ranges": {"system_gpu_count": {"gte": 0, "lte": 0}},
        "terms": {"stage": "pre_merge"},
    }
    shared = Block("l0_cpu", 0, condition, ["unittest/a.py"])
    x86_only = Block("l0_cpu", 1, {**condition, "wildcards": {"cpu": "x86_64"}}, ["unittest/b.py"])
    assert [s.mako["cpu"] for s in stages.values()] == ["x86_64", "aarch64"]
    assert all(block_matches_stage(shared, s) for s in stages.values())
    assert block_matches_stage(x86_only, stages["CPU-Generic-x86-1"])
    assert not block_matches_stage(x86_only, stages["CPU-Generic-arm-1"])


@pytest.mark.parametrize("suffix", ["-1", "-2_of_8", "-3_of_8-cbts"])
def test_scheduled_stage_family(suffix: str) -> None:
    """Cadence names remain shards of one family in both CBTS readers."""
    prefix = "GB300-PyTorch-PerfSanity-Post-Merge"
    assert _stage_group(prefix + suffix) == prefix
    assert stage_family(prefix + suffix) == prefix


def _write_test_db(test_db_dir: Path) -> None:
    test_db_dir.mkdir()
    (test_db_dir / "l0_x_multi_nodes_perf_sanity.yml").write_text(
        yaml.safe_dump(
            {
                "version": "0.0.1",
                "l0_x_multi_nodes_perf_sanity_a": [
                    {
                        "condition": _CONDITION,
                        "tests": ["perf/test_a.py::test_one", "perf/test_a.py::test_two"],
                    }
                ],
                "l0_x_multi_nodes_perf_sanity_b": [
                    {"condition": _CONDITION, "tests": ["perf/test_b.py::test_one"]}
                ],
            },
            sort_keys=False,
        )
    )
    (test_db_dir / "l0_x.yml").write_text(
        yaml.safe_dump(
            {"version": "0.0.1", "l0_x": [{"condition": _CONDITION, "tests": ["unit/test_c.py"]}]}
        )
    )


def test_yaml_index_loads_every_context_of_a_file(tmp_path: Path) -> None:
    """Each context of a multi-context file gets its own blocks and waive lookup."""
    _write_test_db(tmp_path / "test-db")
    index = YAMLIndex.load(tmp_path / "test-db")

    by_context = {block.yaml_stem: block.tests for block in index.blocks}
    assert by_context == {
        "l0_x_multi_nodes_perf_sanity_a": ["perf/test_a.py::test_one", "perf/test_a.py::test_two"],
        "l0_x_multi_nodes_perf_sanity_b": ["perf/test_b.py::test_one"],
        "l0_x": ["unit/test_c.py"],
    }
    matches = index.find_matches_for_waive("perf/test_b.py::test_one")
    assert [block.yaml_stem for block, _ in matches] == ["l0_x_multi_nodes_perf_sanity_b"]


def test_waive_selects_most_specific_entry_in_each_context(tmp_path: Path) -> None:
    """PR #23436 removes one waive for a test registered at different depths."""
    sparse = "unittest/_torch/attention/sparse"
    csa2 = f"{sparse}/csa2"
    waive = f"{csa2}/test_module.py::test_fused_native_index_q_and_graph"
    b200_entry = f"{sparse} --ignore={sparse}/dsa"
    excludes_csa2 = f"{sparse} --ignore={csa2}"
    test_db = tmp_path / "test-db"
    test_db.mkdir()
    for stem, entries in {
        "l0_b200": [b200_entry, "unittest/_torch/attention"],
        "l0_b300": [excludes_csa2, csa2],
        "l0_excluded": [excludes_csa2],
    }.items():
        (test_db / f"{stem}.yml").write_text(
            yaml.safe_dump({stem: [{"tests": [entry]} for entry in entries]})
        )
    stages = {
        name: Stage(name, stem, "x86_64", 1, 1)
        for name, stem in {
            "DGX_B200-PyTorch-1": "l0_b200",
            "DGX_B300-PyTorch-1": "l0_b300",
            "Excluded-PyTorch-1": "l0_excluded",
        }.items()
    }
    pr = PRInputs(
        changed_files=[WAIVES_FILE],
        diffs={WAIVES_FILE: f"@@ -1 +0,0 @@\n-{waive} SKIP (https://nvbugs/7039506)\n"},
    )

    result = WaivesRule(YAMLIndex.load(test_db), stages).apply(pr)

    assert result is not None
    assert result.scope == "waiveonly"
    assert result.affected_stages == {"DGX_B200-PyTorch-1", "DGX_B300-PyTorch-1"}
    assert result.block_filters == {
        ("l0_b200", 0): {sparse: {waive}},
        ("l0_b300", 1): {csa2: {waive}},
    }
    filtered = tmp_path / "filtered"
    write_filtered_test_db(test_db, filtered, result.block_filters)
    assert yaml.safe_load((filtered / "l0_b200.yml").read_text()) == {
        "l0_b200": [{"tests": [b200_entry]}]
    }
    assert yaml.safe_load((filtered / "l0_b300.yml").read_text()) == {
        "l0_b300": [{"tests": [csa2]}]
    }


def test_narrowed_test_db_has_one_file_per_context(tmp_path: Path) -> None:
    """Both narrowed test-dbs write each affected context alone to `<context>.yml`."""
    _write_test_db(tmp_path / "test-db")

    filtered = tmp_path / "filtered"
    write_filtered_test_db(
        tmp_path / "test-db",
        filtered,
        {("l0_x_multi_nodes_perf_sanity_b", 0): {"perf/test_b.py": {"perf/test_b.py::test_one"}}},
    )
    assert sorted(p.name for p in filtered.glob("*.yml")) == ["l0_x_multi_nodes_perf_sanity_b.yml"]
    assert yaml.safe_load((filtered / "l0_x_multi_nodes_perf_sanity_b.yml").read_text()) == {
        "version": "0.0.1",
        "l0_x_multi_nodes_perf_sanity_b": [
            {"condition": _CONDITION, "tests": ["perf/test_b.py::test_one"]}
        ],
    }

    coverage = tmp_path / "coverage"
    write_coverage_test_db(
        tmp_path / "test-db",
        coverage,
        {("l0_x_multi_nodes_perf_sanity_a", 0): {"perf/test_a.py::test_two"}},
    )
    assert sorted(p.name for p in coverage.glob("*.yml")) == ["l0_x_multi_nodes_perf_sanity_a.yml"]
    assert yaml.safe_load((coverage / "l0_x_multi_nodes_perf_sanity_a.yml").read_text()) == {
        "version": "0.0.1",
        "l0_x_multi_nodes_perf_sanity_a": [
            {"condition": _CONDITION, "tests": ["perf/test_a.py::test_one"]}
        ],
    }
