# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Executor thread pin planning without a node-unique GPU identity."""

import threading
from types import SimpleNamespace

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


@pytest.mark.parametrize(
    ("variable", "model_cores", "managed", "pinned"),
    [
        (None, 0, True, False),
        (None, 2, True, True),
        (None, 2, False, False),
        ("2", 0, False, True),
        ("0", 2, True, False),
        ("two", 2, True, False),
    ],
    ids=[
        "no_request",
        "model",
        "model_affinity_opt_out",
        "variable",
        "variable_off",
        "variable_invalid",
    ],
)
def test_the_executor_pin_is_known_before_its_thread_exists(
    monkeypatch: pytest.MonkeyPatch,
    variable: str | None,
    model_cores: int,
    managed: bool,
    pinned: bool,
) -> None:
    """Once the model is loaded, the engine asks whether the executor thread will be pinned, so that
    its result host waits spin there (host_completion.set_executor_thread_pinned). The answer comes
    from the settings arm_executor_thread reads at loop entry, and the two agree in every case: a
    model's request, under the affinity opt-out too, the variable either way, and an invalid variable,
    which pins nothing. Fail-before: nothing answered before the thread pinned itself."""
    from tensorrt_llm._torch.pyexecutor.runtime_hooks import RuntimeHooks
    from tensorrt_llm.llmapi import utils as llmapi_utils

    if variable is None:
        monkeypatch.delenv(host_stall.PIN_CORES_ENV, raising=False)
    else:
        monkeypatch.setenv(host_stall.PIN_CORES_ENV, variable)
    monkeypatch.setattr(llmapi_utils, "worker_affinity_managed", lambda: managed)
    hooks = RuntimeHooks(executor_thread_pin_cores=model_cores)
    assert host_stall.will_pin_executor_thread(hooks) is pinned

    pins: list[int] = []

    def pin_executor_thread(
        ncores: int, reserve_tail: int | None = None, stop: threading.Event | None = None
    ) -> tuple:
        pins.append(ncores)
        return "cpus=0", None

    monkeypatch.setattr(host_stall, "pin_executor_thread", pin_executor_thread)
    executor = SimpleNamespace(
        model_engine=SimpleNamespace(model=SimpleNamespace(runtime_hooks=hooks)),
        dist=SimpleNamespace(rank=0),
    )
    host_stall.arm_executor_thread(executor)
    assert bool(pins) is pinned
