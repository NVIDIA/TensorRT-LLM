# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Executor thread pin planning without a node-unique GPU identity."""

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
