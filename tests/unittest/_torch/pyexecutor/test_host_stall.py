# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Executor thread pin planning without a node-unique GPU identity."""

from unittest.mock import Mock

import pytest
import torch

from tensorrt_llm._torch.pyexecutor import host_stall

pytestmark = pytest.mark.cpu_only

# Two NUMA nodes of four physical cores, no SMT siblings.
_NUMA = {0: {0, 1, 2, 3}, 1: {4, 5, 6, 7}}


@pytest.fixture
def _no_nvml(monkeypatch):
    monkeypatch.setattr(host_stall, "_PIN_STATE", {})
    monkeypatch.setattr(host_stall, "_topology", lambda: (_NUMA, {}))
    monkeypatch.setattr(host_stall, "_node_gpu_numa", lambda own_dev: ({}, None))
    monkeypatch.setattr(host_stall, "_gpu_numa", lambda dev_index: 0)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)


@pytest.mark.parametrize(
    ("allowed", "skipped"),
    [({0, 1, 2, 3, 4, 5, 6, 7}, True), ({0, 1, 2, 3}, False)],
    ids=["shared_mask", "own_mask"],
)
def test_one_visible_gpu_under_a_shared_mask_skips_the_pin(monkeypatch, _no_nvml, allowed, skipped):
    """Every one-GPU process would be device 0, so under a shared CPU mask they would all take
    the same cores; such a process does not pin. A per-process mask keeps planning."""
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(host_stall.os, "sched_getaffinity", lambda pid: set(allowed), raising=False)

    dedicated, exclude, kept, description = host_stall._plan_executor_pin(1, 0)

    assert kept == allowed
    if skipped:
        assert (dedicated, exclude) == (set(), set())
        assert description == "skipped (no node-unique GPU identity)"
    else:
        assert description != "skipped (no node-unique GPU identity)"
        assert dedicated and dedicated <= allowed


def test_split_socket_cpus(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(host_stall, "_WORKER_POOLS", {})
    siblings = {i: {i % 20, i % 20 + 20} for i in range(40)}
    monkeypatch.setattr(host_stall, "_topology", lambda: ({1: set(siblings)}, siblings))
    monkeypatch.setattr(host_stall, "_node_gpu_numa", lambda dev: ({0: 1, 1: 0, 2: 1}, 2 - dev))
    allowed = set(range(2, 40))
    monkeypatch.setattr(host_stall.os, "sched_getaffinity", lambda _: allowed)
    cpus = list(range(1, 40))
    left = host_stall.split_worker_cpus(2, cpus)
    assert left == [*range(2, 10), *range(22, 30)]
    allowed = set(left)
    assert host_stall.split_worker_cpus(2, cpus) == left
    assert not host_stall.split_worker_cpus(0, cpus)
    allowed = set(cpus)
    assert host_stall.split_worker_cpus(0, cpus) == [*range(10, 20), *range(30, 40)]


def test_rank_zero_pin(monkeypatch: pytest.MonkeyPatch, _no_nvml) -> None:
    executor = Mock(_pin_remask_stop=None, _pin_remask_thread=None)
    bind = Mock(side_effect=PermissionError)
    thread = Mock()
    monkeypatch.setattr(host_stall.threading, "Thread", thread)
    monkeypatch.setattr(host_stall.os, "sched_setaffinity", bind)
    monkeypatch.setattr(host_stall.os, "sched_getaffinity", lambda _: set(range(8)))
    monkeypatch.setattr(host_stall, "_topology", lambda: ({}, {i: {i} for i in range(8)}))
    monkeypatch.setenv("TLLM_NUMA_AWARE_WORKER_AFFINITY", "1")
    for rank, value in [(1, "rank0"), (0, "invalid"), (0, "rank0")]:
        executor.dist.rank = rank
        monkeypatch.setenv(host_stall.PIN_CORES_ENV, value)
        host_stall.arm_executor_thread(executor)
    bind.assert_called_once_with(0, {0})
    bind.side_effect = None
    host_stall.arm_executor_thread(executor)
    monkeypatch.setattr(host_stall.os, "sched_getaffinity", lambda _: {0})
    host_stall.arm_executor_thread(executor)
    assert thread.return_value.start.call_count == 2
    assert thread.call_args.kwargs["args"][1:4] == ({0}, {0}, set(range(8)))
