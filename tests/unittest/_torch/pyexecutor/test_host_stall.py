# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Executor thread pin planning without a node-unique GPU identity."""

import os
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
def test_the_loop_entry_records_its_own_pin_for_its_result_waits(
    monkeypatch: pytest.MonkeyPatch,
    _no_nvml: None,
    variable: str | None,
    model_cores: int,
    managed: bool,
    pinned: bool,
) -> None:
    """At loop entry, arm_executor_thread pins the executor thread as the settings and the pin's plan
    (here a mask with free cores) say: a model's request, under the affinity opt-out too, the
    variable either way, and an invalid variable, which pins nothing. Where it pins the thread, it
    records that for this thread alone (host_completion.set_current_thread_pinned), so its result
    waits spin: sysfs lists its CPUs' SMT siblings."""
    from tensorrt_llm._torch import host_completion
    from tensorrt_llm._torch.pyexecutor.runtime_hooks import RuntimeHooks
    from tensorrt_llm.llmapi import utils as llmapi_utils

    _own_mask(monkeypatch, {0, 1, 2, 3})
    if variable is None:
        monkeypatch.delenv(host_stall.PIN_CORES_ENV, raising=False)
    else:
        monkeypatch.setenv(host_stall.PIN_CORES_ENV, variable)
    monkeypatch.setattr(llmapi_utils, "worker_affinity_managed", lambda: managed)
    hooks = RuntimeHooks(executor_thread_pin_cores=model_cores)
    pins: list[int] = []

    def pin_executor_thread(
        ncores: int, reserve_tail: int | None = None, stop: threading.Event | None = None
    ) -> tuple:
        pins.append(ncores)
        return "cpus=0", threading.Thread(target=lambda: None)  # its remask thread, never started

    monkeypatch.setattr(host_stall, "pin_executor_thread", pin_executor_thread)
    monkeypatch.setattr(host_stall, "_read", _pairs_sysfs)
    host_stall.arm_executor_thread(_executor(hooks))
    assert bool(pins) is pinned
    if pinned:
        assert not host_completion.host_completion_blocking("result")


@pytest.mark.parametrize("pin", ["fails", "pins_nothing"])
@pytest.mark.usefixtures("host_completion_mode")
def test_a_pin_that_does_not_happen_at_loop_entry_lets_result_waits_sleep(
    monkeypatch: pytest.MonkeyPatch, _no_nvml: None, pin: str
) -> None:
    """If the pin fails at loop entry, or finds no core after all, the thread has no cores of its
    own: arm_executor_thread records that, so its result waits sleep."""
    from tensorrt_llm._torch import host_completion
    from tensorrt_llm._torch.pyexecutor.runtime_hooks import RuntimeHooks

    _own_mask(monkeypatch, {0, 1, 2, 3})
    monkeypatch.setenv(host_stall.PIN_CORES_ENV, "1")
    hooks = RuntimeHooks()

    def pin_executor_thread(
        ncores: int, reserve_tail: int | None = None, stop: threading.Event | None = None
    ) -> tuple:
        if pin == "fails":
            raise OSError("sched_setaffinity failed")
        return "skipped (no free cores, shared=0, allowed=4)", None

    monkeypatch.setattr(host_stall, "pin_executor_thread", pin_executor_thread)
    host_stall.arm_executor_thread(_executor(hooks))

    assert host_completion.host_completion_blocking("result")


# The executor thread's TID, and eight CPUs in SMT pairs (0, 1), (2, 3), (4, 5), (6, 7).
_EXEC_TID = 100
_PAIRS = {cpu: {cpu & ~1, cpu | 1} for cpu in range(8)}
_ALL = frozenset(range(8))


def _pairs_sysfs(path: str) -> str:
    """A CPU's thread_siblings_list in sysfs, for the SMT pairs above."""
    prefix, suffix = "/sys/devices/system/cpu/cpu", "/topology/thread_siblings_list"
    assert path.startswith(prefix) and path.endswith(suffix), path
    return ",".join(str(cpu) for cpu in sorted(_PAIRS[int(path[len(prefix) : -len(suffix)])]))


def _threads(monkeypatch: pytest.MonkeyPatch, masks: dict[int, set[int]]) -> dict[int, set[int]]:
    """This process's threads as ``{tid: CPU mask}``, the executor thread's (TID 100) included: the
    masks os.sched_getaffinity reads and os.sched_setaffinity writes, the TIDs /proc/self/task
    lists, the executor thread's own TID, and the SMT pairs above as sysfs lists them."""
    listdir, read = os.listdir, host_stall._read
    prefix, suffix = "/sys/devices/system/cpu/cpu", "/topology/thread_siblings_list"

    def sysfs(path: str) -> str:
        if path.startswith(prefix) and path.endswith(suffix):
            return _pairs_sysfs(path)
        return read(path)

    def sched_getaffinity(pid: int) -> set[int]:
        tid = _EXEC_TID if pid == 0 else pid
        if tid not in masks:
            raise ProcessLookupError(tid)
        return set(masks[tid])

    def sched_setaffinity(pid: int, cpus) -> None:
        masks[_EXEC_TID if pid == 0 else pid] = set(cpus)

    monkeypatch.setattr(host_stall.os, "sched_getaffinity", sched_getaffinity, raising=False)
    monkeypatch.setattr(host_stall.os, "sched_setaffinity", sched_setaffinity, raising=False)
    monkeypatch.setattr(
        host_stall.os,
        "listdir",
        lambda path: [str(tid) for tid in masks] if path == "/proc/self/task" else listdir(path),
    )
    monkeypatch.setattr(host_stall.threading, "get_native_id", lambda: _EXEC_TID)
    monkeypatch.setattr(host_stall, "_read", sysfs)
    return masks


@pytest.mark.parametrize(
    ("masks", "own"),
    [
        ({_EXEC_TID: {2}, 101: set(_ALL - {2, 3}), 102: {0, 1}}, True),
        ({_EXEC_TID: set(_ALL), 101: set(_ALL), 102: set(_ALL)}, False),
        ({_EXEC_TID: {2}, 101: set(_ALL - {2, 3}), 102: {2, 6}}, False),
        ({_EXEC_TID: {2}, 101: set(_ALL - {2, 3}), 102: {3}}, False),
        ({_EXEC_TID: {2}}, False),
    ],
    ids=["pinned", "unpinned", "shared_core", "smt_sibling", "no_other_thread"],
)
@pytest.mark.usefixtures("host_completion_mode")
def test_the_loop_entry_finds_a_thread_on_cores_of_its_own_whoever_pinned_it(
    monkeypatch: pytest.MonkeyPatch, masks: dict[int, set[int]], own: bool
) -> None:
    """With no pin of this module's, the loop entry checks whether the executor thread runs on cores
    of its own anyway: no other thread of the process may run on its CPUs or on their SMT siblings.
    If so, its result waits spin under auto. A thread on every CPU does not count, and neither does
    one whose core, or that core's SMT sibling, another thread may use, nor one with no other thread
    seen to keep off its cores. Fail-before: nothing was checked, so the result waits of a thread
    pinned by another owner slept."""
    from tensorrt_llm._torch import host_completion
    from tensorrt_llm._torch.pyexecutor.runtime_hooks import RuntimeHooks

    monkeypatch.delenv(host_stall.PIN_CORES_ENV, raising=False)
    _threads(monkeypatch, masks)

    host_stall.arm_executor_thread(_executor(RuntimeHooks()))

    assert host_completion.host_completion_blocking("result") is not own


@pytest.mark.parametrize(
    "unread",
    [
        FileNotFoundError("no CPU topology in sysfs"),
        PermissionError("sysfs is not readable"),
        "garbled",
    ],
    ids=["missing", "unreadable", "garbled"],
)
@pytest.mark.usefixtures("host_completion_mode")
def test_a_thread_whose_smt_siblings_cannot_be_read_is_not_on_cores_of_its_own(
    monkeypatch: pytest.MonkeyPatch, unread: Exception | str
) -> None:
    """The executor thread runs on CPU 2 and another thread on CPU 3: disjoint CPUs, but SMT siblings,
    one physical core. Where sysfs lists the siblings, the loop entry does not count the executor
    thread as on cores of its own (smt_sibling above). Where the list cannot be read, because it is
    missing, unreadable or garbled, the topology is unknown, not one CPU per core: the answer is no
    too, and its result waits sleep. Fail-before: an unread list counted as no siblings, so the
    thread counted as on a core of its own, and its result waits spun on a core another thread
    shares."""
    from tensorrt_llm._torch import host_completion
    from tensorrt_llm._torch.pyexecutor.runtime_hooks import RuntimeHooks

    monkeypatch.delenv(host_stall.PIN_CORES_ENV, raising=False)
    _threads(monkeypatch, {_EXEC_TID: {2}, 101: {3}, 102: set(_ALL - {2, 3})})
    read = host_stall._read  # _threads' sysfs, which lists the SMT pairs

    def sysfs(path: str) -> str:
        if path.endswith("/topology/thread_siblings_list"):
            if isinstance(unread, Exception):
                raise unread
            return unread
        return read(path)

    monkeypatch.setattr(host_stall, "_read", sysfs)

    host_stall.arm_executor_thread(_executor(RuntimeHooks()))

    assert host_completion.host_completion_blocking("result")


@pytest.mark.parametrize(
    ("unread", "own"),
    [(None, True), (FileNotFoundError("no CPU topology in sysfs"), False), ("garbled", False)],
    ids=["readable", "missing", "garbled"],
)
@pytest.mark.usefixtures("host_completion_mode")
def test_this_modules_pin_counts_as_cores_of_its_own_where_sysfs_lists_their_siblings(
    monkeypatch: pytest.MonkeyPatch, unread: Exception | str | None, own: bool
) -> None:
    """This module's pin keeps other threads off the SMT siblings its plan read. Where sysfs lists
    the pinned CPUs' siblings, the loop entry counts the executor thread as on cores of its own and
    its result waits spin, as before. Where a list is missing or garbled, the plan may have left a
    sibling to another thread, so the thread does not count and its result waits sleep. Fail-before:
    every pin counted, whatever sysfs said."""
    from tensorrt_llm._torch import host_completion
    from tensorrt_llm._torch.pyexecutor.runtime_hooks import RuntimeHooks

    monkeypatch.setenv(host_stall.PIN_CORES_ENV, "1")
    masks = _threads(monkeypatch, {_EXEC_TID: set(_ALL), 101: set(_ALL)})

    def pin_executor_thread(
        ncores: int, reserve_tail: int | None = None, stop: threading.Event | None = None
    ) -> tuple:
        masks[_EXEC_TID] = {2, 3}  # one physical core: an SMT pair
        return "cpus=2-3", threading.Thread(target=lambda: None)  # its remask thread, never started

    monkeypatch.setattr(host_stall, "pin_executor_thread", pin_executor_thread)
    if unread is not None:
        read = host_stall._read  # _threads' sysfs, which lists the SMT pairs

        def sysfs(path: str) -> str:
            if path.endswith("/topology/thread_siblings_list"):
                if isinstance(unread, Exception):
                    raise unread
                return unread
            return read(path)

        monkeypatch.setattr(host_stall, "_read", sysfs)

    host_stall.arm_executor_thread(_executor(RuntimeHooks()))

    assert host_completion.host_completion_blocking("result") is not own


@pytest.mark.parametrize("left", [False, True], ids=["all_moved_off", "one_left_on_the_sibling"])
@pytest.mark.usefixtures("host_completion_mode")
def test_a_models_own_pin_before_the_loop_keeps_its_result_waits_spinning(
    monkeypatch: pytest.MonkeyPatch, left: bool
) -> None:
    """A model can pin the executor thread itself before the loop, as Kimi K3 ULL's step shell does
    (ExecutorThreadPin, from StepShellEvents.before_overlap_loop). It asks this module for no pin, so
    the plan recorded none. The loop entry then finds the thread on a core of its own, and its
    result waits spin, as without this feature. A thread the pin could not move, here one allowed
    only on the core's SMT sibling, still may use that core, so the waits sleep. Fail-before: the
    record stayed as the plan left it, and the result waits slept on the pinned core."""
    from tensorrt_llm._torch import host_completion
    from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.ops.common import k3_ull_runtime
    from tensorrt_llm._torch.pyexecutor.runtime_hooks import RuntimeHooks

    monkeypatch.delenv(host_stall.PIN_CORES_ENV, raising=False)
    masks = _threads(monkeypatch, {_EXEC_TID: set(_ALL), 101: set(_ALL), 102: set(_ALL)})
    if left:
        masks[103] = {3}
    monkeypatch.setattr(k3_ull_runtime, "smt_siblings", lambda cpu: set(_PAIRS[cpu]))
    monkeypatch.setattr(k3_ull_runtime, "physical_gpu_index", lambda: 0)

    pin = k3_ull_runtime.ExecutorThreadPin.create()
    assert pin is not None and masks[_EXEC_TID] == {pin.cpu} == {2}
    assert masks[101] == masks[102] == set(_ALL - {2, 3})

    host_stall.arm_executor_thread(_executor(RuntimeHooks()))

    assert host_completion.host_completion_blocking("result") is left


class _LoopEntered(Exception):
    """Stops the overlap loop at its first iteration, once its entry has run."""


@pytest.mark.usefixtures("host_completion_mode")
def test_a_pin_made_in_before_overlap_loop_is_recorded_at_loop_entry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The overlap loop calls the model's before_overlap_loop() and only then enters its profiler,
    whose entry (arm_executor_thread) checks whether the executor thread runs on cores of its own.
    So a pin made in the hook, as Kimi K3 ULL's step shell makes one (ExecutorThreadPin), is seen
    and recorded, and the result waits spin. Fail-before: a loop that enters its profiler before it
    calls the hook checks the thread still unpinned, and its result waits sleep."""
    from contextlib import nullcontext
    from unittest.mock import MagicMock, Mock

    from tensorrt_llm._torch import host_completion
    from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.ops.common import k3_ull_runtime
    from tensorrt_llm._torch.pyexecutor import profiling, py_executor
    from tensorrt_llm._torch.pyexecutor.profiling import ProfileController, PyExecutorProfileManager
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
    from tensorrt_llm._torch.pyexecutor.runtime_hooks import RuntimeHooks
    from tensorrt_llm.metrics.perf import PerfMetricsCollector

    monkeypatch.delenv(host_stall.PIN_CORES_ENV, raising=False)
    masks = _threads(monkeypatch, {_EXEC_TID: set(_ALL), 101: set(_ALL), 102: set(_ALL)})
    monkeypatch.setattr(k3_ull_runtime, "smt_siblings", lambda cpu: set(_PAIRS[cpu]))
    monkeypatch.setattr(k3_ull_runtime, "physical_gpu_index", lambda: 0)
    order, pins = [], []
    arm = profiling.arm_executor_thread

    def loop_entry(executor) -> None:
        order.append("loop entry")
        arm(executor)

    def before_overlap_loop() -> None:
        order.append("before_overlap_loop")
        pins.append(k3_ull_runtime.ExecutorThreadPin.create())

    monkeypatch.setattr(profiling, "arm_executor_thread", loop_entry)
    # The profiler's entry, as the profile endpoint tests run it, without a GPU.
    monkeypatch.setenv(profiling.PROFILE_LOG_RANKS_ENV_VAR_NAME, "0")
    monkeypatch.delenv(profiling.PROFILE_START_STOP_ENV_VAR_NAME, raising=False)
    monkeypatch.setattr(profiling.torch.cuda, "Event", Mock())
    monkeypatch.setattr(profiling, "current_cuda_stream", Mock(return_value=None))
    monkeypatch.setattr(profiling, "get_calibrator", Mock(return_value=Mock()))
    monkeypatch.setattr(
        profiling,
        "runtime_hooks_of",
        Mock(return_value=SimpleNamespace(iteration_timing_one_event=False)),
    )
    monkeypatch.setattr(torch.cuda, "set_device", Mock())
    monkeypatch.setattr(py_executor, "CUASSERT", Mock())
    monkeypatch.setattr(py_executor.cudart, "cudaSetDevice", Mock())

    executor = PyExecutor.__new__(PyExecutor)
    executor.device_id = 0
    executor.iter_counter = 0
    executor.iter_perf_stats_interval = 1
    executor.global_rank = 0
    executor.is_warmup = False
    executor.print_log = False
    executor.enable_iter_perf_stats = False
    executor._is_kv_manager_v2 = False
    executor.is_benchmark_disagg = False
    executor.dist = SimpleNamespace(rank=0, pp_size=1)
    executor.model_engine = SimpleNamespace(
        model=SimpleNamespace(runtime_hooks=RuntimeHooks()), iter_states="decode"
    )
    executor._executor_events = SimpleNamespace(before_overlap_loop=before_overlap_loop)
    executor._defer_generation_only_release = False
    executor._overlap_loop_stream_scope = nullcontext
    executor._postlaunch_admission_scope = nullcontext
    executor.hang_detector = MagicMock()
    executor.hang_detector.checkpoint.side_effect = _LoopEntered
    executor._profile_controller = ProfileController(
        rank=0,
        current_iteration=lambda: executor.iter_counter,
        is_warmup=lambda: False,
        broadcast_start=lambda config: None,
        broadcast_stop=lambda: None,
    )
    executor._perf_metrics = PerfMetricsCollector()
    executor.perf_manager = SimpleNamespace(take_encoder_gpu_times_ms=lambda: [])
    executor._profile_manager = PyExecutorProfileManager(executor)

    with pytest.raises(_LoopEntered):
        PyExecutor._executor_loop_overlap(executor)

    assert order == ["before_overlap_loop", "loop entry"]
    assert pins[0] is not None and masks[_EXEC_TID] == {2}
    assert not host_completion.host_completion_blocking("result")


@pytest.mark.usefixtures("host_completion_mode")
def test_with_0_the_loop_entry_reads_no_thread(monkeypatch: pytest.MonkeyPatch) -> None:
    """With TLLM_HOST_COMPLETION_EVENTS=0 the result waits spin anyway, so the loop entry reads no
    thread's mask for them. Fail-before: nothing was read either; this keeps the check off where it
    cannot change a wait."""
    from tensorrt_llm._torch import host_completion
    from tensorrt_llm._torch.pyexecutor.runtime_hooks import RuntimeHooks

    monkeypatch.setenv("TLLM_HOST_COMPLETION_EVENTS", "0")
    host_completion.host_completion_policy.cache_clear()
    monkeypatch.delenv(host_stall.PIN_CORES_ENV, raising=False)
    reads: list[int] = []

    def sched_getaffinity(pid: int) -> set[int]:
        reads.append(pid)
        return {2}

    monkeypatch.setattr(host_stall.os, "sched_getaffinity", sched_getaffinity, raising=False)

    host_stall.arm_executor_thread(_executor(RuntimeHooks()))

    assert reads == []
    assert not host_completion.host_completion_blocking("result")
