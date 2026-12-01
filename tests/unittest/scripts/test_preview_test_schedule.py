# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""preview_test_schedule.py renders each CI stage family's entries and flags empty shards."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))

import preview_test_schedule as schedule  # noqa: E402

pytestmark = pytest.mark.cpu_only

GROOVY = """
    def x86 = [
        // "Commented-1": ["a10", "l0_a10", 1, 9],
        "A10-PyTorch-1": ["a10", "l0_a10", 1, 2],
        "A10-PyTorch-2": ["a10", "l0_a10", 2, 2],
        "CPU-Generic-x86-1": ["cpu", "l0_cpu", 1, 1],
        "DGX_B200-4_GPUs-PyTorch-1": ["auto:dgx-b200-flex", "l0_dgx_b200", 1, 1, 4, 1, true],
        "DGX_B200-8_GPUs-PyTorch-Post-Merge-1": ["auto:dgx-b200-flex", "l0_dgx_b200", 1, 1, 8, 1, true],
        "GB200-8_GPUs-2_Nodes-PyTorch-1": ["auto:gb200-flex", "l0_gb200_multi_nodes", 1, 2, 8, 2],
        "GB200-8_GPUs-2_Nodes-PyTorch-2": ["auto:gb200-flex", "l0_gb200_multi_nodes", 2, 2, 8, 2],
    ]
    sbsa += buildStageConfigs(
        "GB300-8_GPUs-2_Nodes-PyTorch-Post-Merge-{split}_of_2",
        "auto:gb300-flex",
        "l0_gb300_multi_nodes",
        2,
        8,
        2,
        true)
"""


def _block(stage, tests, gpus=(1, 1), gpu=None, backend="pytorch", **terms):
    condition = {
        "ranges": {"system_gpu_count": {"gte": gpus[0], "lte": gpus[1]}},
        "terms": {"stage": stage, "backend": backend, **terms},
    }
    if gpu:
        condition["wildcards"] = {"gpu": [gpu], "linux_distribution_name": "ubuntu*"}
    return {"condition": condition, "tests": tests}


TEST_DB = {
    "l0_a10": [
        _block(
            "pre_merge", ["a.py::test_one TIMEOUT (30)", "a.py::test_two ISOLATION"], gpu="*a10*"
        ),
        _block("pre_merge", ["a.py::test_on_cpp"], gpu="*a10*", backend="cpp"),
        _block("post_merge", ["a.py::test_post"], gpu="*a10*"),
    ],
    "l0_cpu": [_block("pre_merge", ["unittest/tools"], gpus=(0, 0), backend="generic")],
    "l0_dgx_b200": [
        _block("pre_merge", ["b.py::test_four_gpus"], gpus=(4, 4), gpu="*b200*"),
        _block("pre_merge", ["b.py::test_eight_gpus"], gpus=(8, 8), gpu="*b200*"),
        _block("post_merge", ["b.py::test_eight_post"], gpus=(8, 8), gpu="*b200*"),
        _block(
            "pre_merge", ["b.py::test_deepseek"], gpus=(4, 4), gpu="*b200*", auto_trigger="deepseek"
        ),
    ],
    "l0_gb200_multi_nodes": [_block("pre_merge", ["c.py::test_dep8"], gpus=(8, 8), gpu="*gb200*")],
    "l0_gb300_multi_nodes": [
        _block("post_merge", ["d.py::test_a", "d.py::test_b"], gpus=(8, 8), gpu="*gb300*")
    ],
}


def _schedule():
    families = schedule.parse_stage_families(GROOVY)
    for family in families.values():
        family.entries = schedule.render_entries(family, TEST_DB)
    return families


def test_stage_families_cover_long_short_and_built_stages():
    families = schedule.parse_stage_families(GROOVY)
    assert set(families) == {
        "A10-PyTorch",
        "CPU-Generic-x86",
        "DGX_B200-4_GPUs-PyTorch",
        "DGX_B200-8_GPUs-PyTorch-Post-Merge",
        "GB200-8_GPUs-2_Nodes-PyTorch",
        "GB300-8_GPUs-2_Nodes-PyTorch-Post-Merge_of_2",
    }
    a10 = families["A10-PyTorch"]
    assert (a10.context, a10.splits, a10.gpus, a10.nodes) == ("l0_a10", 2, 1, 1)
    gb200 = families["GB200-8_GPUs-2_Nodes-PyTorch"]
    assert (gb200.splits, gb200.gpus, gb200.nodes) == (2, 8, 2)
    built = families["GB300-8_GPUs-2_Nodes-PyTorch-Post-Merge_of_2"]
    assert (built.context, built.splits, built.gpus, built.nodes) == (
        "l0_gb300_multi_nodes",
        2,
        8,
        2,
    )


def test_stage_options_follow_the_stage_name():
    options = schedule.stage_options("GB200-8_GPUs-2_Nodes-PyTorch-DeepSeek-Post-Merge", 8)
    assert options["stage"] == "post_merge"
    assert options["backend"] == "pytorch"
    assert options["auto_trigger"] == "deepseek"
    assert options["orchestrator"] == "mpi"
    assert (options["gpu"], options["system_gpu_count"], options["cpu"]) == (
        "gb200",
        "8",
        "aarch64",
    )
    assert schedule.stage_options("CPU-Generic-arm", 1)["system_gpu_count"] == "0"
    assert schedule.stage_options("CPU-Generic-arm", 1)["cpu"] == "aarch64"
    assert schedule.stage_options("GR100-PyTorch-Post-Merge", 1)["compute_capability"] == "10.7"
    assert "compute_capability" not in schedule.stage_options("DGX_B200-PyTorch", 1)


def test_entries_follow_stage_type_backend_gpu_count_and_trigger():
    families = _schedule()
    assert families["A10-PyTorch"].entries == ["a.py::test_one", "a.py::test_two"]
    assert families["CPU-Generic-x86"].entries == ["unittest/tools"]
    assert families["DGX_B200-4_GPUs-PyTorch"].entries == ["b.py::test_four_gpus"]
    assert families["DGX_B200-8_GPUs-PyTorch-Post-Merge"].entries == ["b.py::test_eight_post"]


def test_a_stage_with_fewer_entries_than_shards_is_reported():
    assert [f.name for f in schedule.empty_shards(_schedule())] == ["GB200-8_GPUs-2_Nodes-PyTorch"]


def test_shard_minutes_count_unrecorded_entries_at_the_mean():
    durations = {"a.py::test_one": 600.0, "a.py::test_two": 1200.0}
    entries = ["a.py::test_one", "a.py::test_two", "a.py::test_new"]
    assert schedule.shard_minutes(entries, 2, durations) == pytest.approx(
        (600 + 1200 + 900) / 2 / 60
    )
    assert schedule.shard_minutes([], 2, durations) == 0.0


def test_changes_list_moved_entries_and_shard_counts():
    before = _schedule()
    after = _schedule()
    after["DGX_B200-4_GPUs-PyTorch"].entries = []
    after["GB200-8_GPUs-2_Nodes-PyTorch"].splits = 1
    lines = schedule.describe_changes(before, after, {"b.py::test_four_gpus": 120.0})
    assert lines == [
        "- `DGX_B200-4_GPUs-PyTorch`: entries 1 in 1 -> 0 in 1 shards, ~2 -> ~0 min per shard",
        "  - removed `b.py::test_four_gpus`",
        "- `GB200-8_GPUs-2_Nodes-PyTorch`: entries 1 in 2 -> 1 in 1 shards, ~0 -> ~0 min per shard"
        " (1 without a recorded duration)",
    ]


@pytest.mark.parametrize(
    "entry,expected",
    [
        ("a.py::test_x TIMEOUT (90)", "a.py::test_x"),
        ("a.py::test_x TIMEOUT (90) ISOLATION", "a.py::test_x"),
        ("unittest/dir --ignore=unittest/dir/b.py", "unittest/dir --ignore=unittest/dir/b.py"),
    ],
)
def test_markers_are_stripped_from_entries(entry, expected):
    assert schedule.normalize_entry(entry) == expected
