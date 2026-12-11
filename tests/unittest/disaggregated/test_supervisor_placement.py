# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
from copy import deepcopy
from unittest.mock import AsyncMock

import pytest

from tensorrt_llm.commands import supervisor_placement as placement
from tensorrt_llm.commands.standby_launch import _node_command

pytestmark = pytest.mark.cpu_only


def test_group_replicas_share_the_full_allocation_across_profiles():
    inventory = {h: [f"{h}-{i}" for i in range(4)] for h in ("a", "b", "c")}
    groups = {
        "fixed": [{"context": 2}],
        "fixed-gen": [{"gen": 2}],
        "elastic": [{"wide": 8}, {"left": 4, "right": 4}, {str(i): 2 for i in range(4)}],
    }
    shapes = {"elastic": (2, 4), "fixed": (1, 2), "fixed-gen": (1, 2)}
    actual = placement.plan_placements(inventory, groups, group_shapes=shapes)
    elastic = actual["elastic"]
    assert elastic["wide"] == {"a": inventory["a"], "b": inventory["b"]}
    assert elastic["left"] == {"a": inventory["a"]}
    assert elastic["right"] == {"b": inventory["b"]}
    assert [next(iter(elastic[str(i)].values())) for i in range(4)] == [
        inventory["a"][:2],
        inventory["a"][2:],
        inventory["b"][:2],
        inventory["b"][2:],
    ]
    assert actual["fixed"]["context"] == {"c": inventory["c"][:2]}
    assert actual["fixed-gen"]["gen"] == {"c": inventory["c"][2:]}
    assert (
        placement.plan_placements(
            {h: list(reversed(ids)) for h, ids in reversed(inventory.items())},
            groups,
            actual,
            group_shapes=shapes,
        )
        == actual
    )
    for host, ids in (("a", inventory["a"]), ("c", inventory["c"]), ("b", list("1234"))):
        stale = deepcopy(actual)
        stale["elastic"]["right"] = {host: ids}
        with pytest.raises(ValueError, match="Retained|retained"):
            placement.plan_placements(inventory, groups, stale, group_shapes=shapes)
    stale = deepcopy(actual)
    stale["fixed-gen"]["gen"] = actual["fixed"]["context"]
    with pytest.raises(ValueError, match="overlaps another group"):
        placement.plan_placements(inventory, groups, stale, group_shapes=shapes)


def test_each_replica_has_a_uniform_local_world_on_irregular_shapes():
    inventory = {h: [f"{h}{i}" for i in range(4)] for h in ("a", "b", "c")}
    profiles = {"g": [{"one": 12}, {"left": 6, "right": 6}]}
    actual = placement.plan_placements(inventory, profiles, group_shapes={"g": (3, 4)})["g"]
    assert actual["left"] == {host: ids[:2] for host, ids in inventory.items()}
    assert actual["right"] == {host: ids[2:] for host, ids in inventory.items()}
    with pytest.raises(ValueError, match="disjoint node/GPU"):
        placement.plan_placements(inventory, profiles, group_shapes={"g": (2, 6)})
    with pytest.raises(ValueError, match="cover all"):
        placement.plan_placements(inventory, {"g": [{"short": 2}]}, group_shapes={"g": (3, 4)})


def test_insufficient_eligible_nodes_on_a_large_uniform_allocation():
    inventory = {f"n{i}": [f"gpu-{i}-{j}" for j in range(4)] for i in range(50)}
    shapes = {"first": (32, 3), "second": (32, 2)}
    profiles = {"first": [{"a": 96}], "second": [{"b": 64}]}
    with pytest.raises(ValueError, match="disjoint node/GPU"):
        placement.plan_placements(inventory, profiles, group_shapes=shapes)


def test_world_size_and_rank_launcher_use_ordinary_worker_config(tmp_path, monkeypatch):
    config = tmp_path / "worker.yaml"
    config.write_text(
        "tensor_parallel_size: 2\npipeline_parallel_size: 2\ncontext_parallel_size: 2\n"
        "moe_expert_parallel_size: 2\nenable_attention_dp: true\n"
    )
    assert placement.worker_world_size(config) == 8
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    nodes = {host: [f"{host}{i}" for i in range(4)] for host in ("worker1", "worker2")}
    command = placement.worker_command("hf/model", config, nodes, 8101, role="context")
    assert command[0] == "srun"
    assert {"--ntasks=8", "--ntasks-per-node=4", "--nodelist=worker1,worker2"} <= set(command)
    assert command[command.index("{rank_exec}") + 1 : command.index("hf/model")] == [
        "env",
        "TRTLLM_DISAGG_ROLE=context",
        "trtllm-llmapi-launch",
        "trtllm-serve",
    ]
    assert command[command.index("--host") + 1] == "worker1"
    monkeypatch.delenv("SLURM_JOB_ID")
    local = placement.worker_command(
        "hf/model", config, {"worker1": nodes["worker1"]}, 8102, role="generation"
    )
    assert local[0] == "trtllm-serve" and "--enable_sleep_mode" in local


def test_allocation_discovery_matches_every_scheduler_node(monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    monkeypatch.setenv("SLURM_JOB_NODELIST", "node[1-2]")
    capture = AsyncMock(side_effect=[b"node1\nnode2\n", b'["node2",["y"]]\n["node1",["x"]]\n'])
    monkeypatch.setattr(placement, "_capture", capture)
    assert list(asyncio.run(placement.discover_allocation()).items()) == [
        ("node1", ["x"]),
        ("node2", ["y"]),
    ]
    assert capture.await_args.args[0][0] == "srun"
    probe = _node_command("node2", ["-c", "pass"])
    assert probe[0] == "srun" and "--nodelist=node2" in probe and probe[-2:] == ["-c", "pass"]
    capture.side_effect = [b"node1\nnode2\n", b'["node1",["x"]]\n']
    with pytest.raises(RuntimeError, match="Incomplete"):
        asyncio.run(placement.discover_allocation())
