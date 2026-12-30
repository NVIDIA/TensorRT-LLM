# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for RayExecutor placement group bundle index validation."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import tensorrt_llm.llmapi.engine_client.ray_executor as ray_exec_mod
from tensorrt_llm.llmapi.engine_client.ray_executor import RayExecutor

pytestmark = pytest.mark.cpu_only


def _make_executor(world_size: int = 2) -> RayExecutor:
    executor = RayExecutor.__new__(RayExecutor)
    executor.world_size = world_size
    return executor


@pytest.mark.parametrize(
    ("env_val", "expected_indices"),
    [
        ("0,1", [0, 1]),
        ("1,0", [1, 0]),
        ("0,3", [0, 3]),
    ],
)
def test_bundle_indices_env_accepts_valid_range(
    monkeypatch: pytest.MonkeyPatch,
    env_val: str,
    expected_indices: list[int],
) -> None:
    fake_pg = SimpleNamespace(bundle_specs=[{}, {}, {}, {}])
    monkeypatch.setattr(ray_exec_mod, "get_current_placement_group", lambda: fake_pg)
    monkeypatch.setenv("TRTLLM_RAY_BUNDLE_INDICES", env_val)

    pg, indices = _make_executor(world_size=2)._get_placement_group(tp_size=2, worker_kwargs={})

    assert pg is fake_pg
    assert indices == expected_indices


@pytest.mark.parametrize(
    "env_val",
    [
        "-1,0",
        "0,-1",
        "-3,-2",
        "0,4",
        "4,5",
    ],
)
def test_bundle_indices_env_rejects_out_of_range(
    monkeypatch: pytest.MonkeyPatch,
    env_val: str,
) -> None:
    fake_pg = SimpleNamespace(bundle_specs=[{}, {}, {}, {}])
    monkeypatch.setattr(ray_exec_mod, "get_current_placement_group", lambda: fake_pg)
    monkeypatch.setenv("TRTLLM_RAY_BUNDLE_INDICES", env_val)

    with pytest.raises(ValueError, match="out of range"):
        _make_executor(world_size=2)._get_placement_group(tp_size=2, worker_kwargs={})


def test_bundle_indices_env_rejects_duplicates(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_pg = SimpleNamespace(bundle_specs=[{}, {}, {}, {}])
    monkeypatch.setattr(ray_exec_mod, "get_current_placement_group", lambda: fake_pg)
    monkeypatch.setenv("TRTLLM_RAY_BUNDLE_INDICES", "1,1")

    with pytest.raises(ValueError, match="duplicate"):
        _make_executor(world_size=2)._get_placement_group(tp_size=2, worker_kwargs={})


def test_bundle_indices_env_rejects_wrong_count(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_pg = SimpleNamespace(bundle_specs=[{}, {}, {}, {}])
    monkeypatch.setattr(ray_exec_mod, "get_current_placement_group", lambda: fake_pg)
    monkeypatch.setenv("TRTLLM_RAY_BUNDLE_INDICES", "0,1,2")

    with pytest.raises(ValueError, match="world_size"):
        _make_executor(world_size=2)._get_placement_group(tp_size=2, worker_kwargs={})


def test_bundle_indices_env_requires_global_placement_group(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ray_exec_mod, "get_current_placement_group", lambda: None)
    monkeypatch.setenv("TRTLLM_RAY_BUNDLE_INDICES", "0,1")

    with pytest.raises(ValueError, match="No global placement group"):
        _make_executor(world_size=2)._get_placement_group(tp_size=2, worker_kwargs={})
