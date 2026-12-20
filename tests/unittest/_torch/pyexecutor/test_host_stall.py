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


def _own_mask(monkeypatch, allowed, reserve_tail="0"):
    """One visible GPU under a CPU mask of its own, ``allowed`` (less than three quarters of the
    online cores, so the plan stays inside it), and ``reserve_tail`` cores left at each node's tail."""
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(host_stall.os, "sched_getaffinity", lambda pid: set(allowed), raising=False)
    monkeypatch.setenv(host_stall.PIN_RESERVE_TAIL_ENV, reserve_tail)


def _executor(hooks):
    return SimpleNamespace(
        model_engine=SimpleNamespace(model=SimpleNamespace(runtime_hooks=hooks)),
        dist=SimpleNamespace(rank=0),
    )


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
@pytest.mark.usefixtures("host_completion_mode")
def test_the_executor_pin_is_known_before_its_thread_exists(
    monkeypatch: pytest.MonkeyPatch,
    _no_nvml: None,
    variable: str | None,
    model_cores: int,
    managed: bool,
    pinned: bool,
) -> None:
    """Once the model is loaded, the engine asks whether the executor thread will be pinned, so that
    its result host waits spin there (host_completion.set_executor_thread_pinned). The answer comes
    from what arm_executor_thread reads at loop entry, the settings and the pin's plan (here a mask
    with free cores), and the two agree in every case: a model's request, under the affinity
    opt-out too, the variable either way, and an invalid variable, which pins nothing.
    Fail-before: nothing answered before the thread pinned itself."""
    from tensorrt_llm._torch.pyexecutor.runtime_hooks import RuntimeHooks
    from tensorrt_llm.llmapi import utils as llmapi_utils

    _own_mask(monkeypatch, {0, 1, 2, 3})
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
    host_stall.arm_executor_thread(_executor(hooks))
    assert bool(pins) is pinned


@pytest.mark.parametrize(
    ("allowed", "reserve_tail"),
    [({0, 1}, "8"), ({0, 1, 2, 3}, "eight")],
    ids=["no_free_core", "invalid_reserve_tail"],
)
def test_a_pin_whose_plan_pins_nothing_is_not_predicted(
    monkeypatch: pytest.MonkeyPatch, _no_nvml: None, allowed: set[int], reserve_tail: str
) -> None:
    """The engine's answer is the pin's plan, not its request: a mask of two cores, both in the
    reserved tail, leaves no core free, and an invalid TRTLLM_EXECUTOR_THREAD_PIN_RESERVE_TAIL
    fails the plan. Either way the executor thread will not have cores of its own, so the answer
    is no and its result waits keep sleeping; no plan is kept. Fail-before: any positive core
    count answered yes, and result waits spun on a thread with no cores of its own."""
    from tensorrt_llm._torch.pyexecutor.runtime_hooks import RuntimeHooks

    _own_mask(monkeypatch, allowed, reserve_tail)
    monkeypatch.setenv(host_stall.PIN_CORES_ENV, "2")

    assert host_stall.will_pin_executor_thread(RuntimeHooks()) is False
    assert host_stall._PIN_STATE == {}


@pytest.mark.parametrize("pin", ["fails", "pins_nothing"])
@pytest.mark.usefixtures("host_completion_mode")
def test_a_pin_that_does_not_happen_at_loop_entry_lets_result_waits_sleep(
    monkeypatch: pytest.MonkeyPatch, _no_nvml: None, pin: str
) -> None:
    """The plan found cores, so the engine recorded that the executor thread will be pinned, and
    its result waits spin under auto. If the pin then fails at loop entry, or finds no core after
    all, the thread has no cores of its own: arm_executor_thread records that, so result waits
    from then on sleep. Fail-before: the record stayed, and result waits spun on an unpinned
    thread."""
    from tensorrt_llm._torch import host_completion
    from tensorrt_llm._torch.pyexecutor.runtime_hooks import RuntimeHooks

    _own_mask(monkeypatch, {0, 1, 2, 3})
    monkeypatch.setenv(host_stall.PIN_CORES_ENV, "1")
    hooks = RuntimeHooks()
    host_completion.set_executor_thread_pinned(host_stall.will_pin_executor_thread(hooks))
    assert not host_completion.host_completion_blocking("result")

    def pin_executor_thread(
        ncores: int, reserve_tail: int | None = None, stop: threading.Event | None = None
    ) -> tuple:
        if pin == "fails":
            raise OSError("sched_setaffinity failed")
        return "skipped (no free cores, shared=0, allowed=4)", None

    monkeypatch.setattr(host_stall, "pin_executor_thread", pin_executor_thread)
    host_stall.arm_executor_thread(_executor(hooks))

    assert host_completion.host_completion_blocking("result")


def test_the_loop_entry_pins_the_cores_the_prediction_planned(
    monkeypatch: pytest.MonkeyPatch, _no_nvml: None
) -> None:
    """The prediction makes the plan, from the mask the executor thread starts with, and keeps it.
    The loop entry pins those same cores without planning again, so the two cannot disagree.
    Fail-before: the prediction made no plan; the loop entry made the first one."""
    from tensorrt_llm._torch.pyexecutor.runtime_hooks import RuntimeHooks

    reads: list[int] = []
    pinned: list[set[int]] = []

    def sched_getaffinity(pid: int) -> set[int]:
        reads.append(pid)
        return {0, 1, 2, 3}

    _own_mask(monkeypatch, {0, 1, 2, 3})
    monkeypatch.setattr(host_stall.os, "sched_getaffinity", sched_getaffinity, raising=False)
    monkeypatch.setattr(
        host_stall.os,
        "sched_setaffinity",
        lambda pid, cpus: pinned.append(set(cpus)),
        raising=False,
    )
    # The remask thread would change the masks of this process's other threads: it returns at once.
    monkeypatch.setattr(host_stall, "_remask_loop", lambda *args: None)
    monkeypatch.setenv(host_stall.PIN_CORES_ENV, "2")
    hooks = RuntimeHooks()

    assert host_stall.will_pin_executor_thread(hooks)
    assert len(reads) == 1
    ((planned, *_),) = host_stall._PIN_STATE.values()

    executor = _executor(hooks)
    host_stall.arm_executor_thread(executor)
    executor._pin_remask_thread.join(timeout=5)

    assert pinned == [planned] == [{2, 3}]
    assert len(reads) == 1
