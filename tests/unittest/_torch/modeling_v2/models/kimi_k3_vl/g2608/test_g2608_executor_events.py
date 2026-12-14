# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Checks of the executor's calls into the Kimi K3 Helix16 generation target's executor events.

``PyExecutor.__init__`` reads the target's events once, and only with ``TRTLLM_K3_ULL_GEN=1``;
``PyExecutor._executor_loop_overlap`` then calls ``before_overlap_loop()`` on the loop's thread
before the loop starts and ``on_iteration(iteration)`` before it schedules each iteration. With the
switch off the executor touches no hook object and the loop runs its own statements only.

The loop runs on an executor built without its constructor, with stand-ins for the members the
first statements of the loop use, as this tree's other executor tests do.
"""

import ast
import contextlib
import inspect
import json
import os
import subprocess
import sys
import textwrap
import threading
from unittest import mock

import pytest
import torch

from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.g2608 import hooks
from tensorrt_llm._torch.pyexecutor import py_executor as py_executor_module
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

SWITCH = hooks.ULL_GEN_ENV


# ---------------------------------------------------------------------------- the overlap loop


def _loop_executor(record, num_retries=0):
    """An executor whose overlap loop runs ``num_retries`` retried iterations, then stops.

    ``record`` (a ``mock.Mock``) receives the loop's calls in order.
    """
    ex = object.__new__(PyExecutor)
    ex.device_id = 0
    ex.iter_counter = 7
    ex.is_benchmark_disagg = False
    ex.enable_iter_perf_stats = False
    ex._phase_log = None
    ex._resource_governor_enabled = False
    ex._is_kv_manager_v2 = False
    ex._benchmark_has_insufficient_kv_global = False

    @contextlib.contextmanager
    def profiler():
        yield record.profile_step

    ex._profiler = profiler
    ex.hang_detector = mock.MagicMock()
    ex.hang_detector.__exit__.return_value = False  # exceptions in the loop propagate
    ex.hang_detector.checkpoint = record.checkpoint
    ex._handle_disagg_cache_errors_synced = record.handle_disagg_cache_errors
    ex._wait_for_model_engine_input_copy = record.wait_for_input_copy
    scheduled = [(mock.Mock(), None)] * num_retries + [(None, None)]
    ex._prepare_and_schedule_batch = mock.Mock(side_effect=scheduled)
    record.attach_mock(ex._prepare_and_schedule_batch, "prepare_and_schedule_batch")
    ex._check_benchmark_disagg_gate = mock.Mock(return_value=(True, True))
    ex._finalize_adp_dummy_allocation = record.finalize_adp_dummy_allocation
    ex._flush_pending_transfer_responses = record.flush_pending_transfer_responses
    return ex


@pytest.fixture
def no_device(monkeypatch):
    """The loop's device selection is a no-op (the loop body is what these tests check)."""
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(py_executor_module, "CUASSERT", lambda result: None)


def _names(record):
    return [call[0] for call in record.mock_calls]


def test_loop_with_switch_off_runs_its_own_statements_only(no_device):
    record = mock.Mock()
    ex = _loop_executor(record, num_retries=1)
    assert "_k3_ull_executor_events" not in vars(ex)
    interval = sys.getswitchinterval()
    affinity = os.sched_getaffinity(0)

    ex._executor_loop_overlap()

    # The loop's own order: checkpoint, profiler step, ... on every iteration.
    assert _names(record) == [
        "checkpoint",
        "profile_step",
        "handle_disagg_cache_errors",
        "wait_for_input_copy",
        "prepare_and_schedule_batch",
        "finalize_adp_dummy_allocation",
        "flush_pending_transfer_responses",
        "checkpoint",
        "profile_step",
        "handle_disagg_cache_errors",
        "wait_for_input_copy",
        "prepare_and_schedule_batch",
        "flush_pending_transfer_responses",
    ]
    assert ex._event_loop_completed is True
    assert sys.getswitchinterval() == interval
    assert os.sched_getaffinity(0) == affinity
    assert "_k3_ull_executor_events" not in vars(ex)


def test_loop_with_switch_on_calls_the_events_in_order(no_device):
    record = mock.Mock()
    ex = _loop_executor(record, num_retries=2)
    events = mock.Mock(spec=["before_overlap_loop", "on_iteration"])
    record.attach_mock(events.before_overlap_loop, "before_overlap_loop")
    record.attach_mock(events.on_iteration, "on_iteration")
    ex._k3_ull_executor_events = events
    threads = []
    events.before_overlap_loop.side_effect = lambda: threads.append(threading.get_ident())

    runner = threading.Thread(target=ex._executor_loop_overlap)
    runner.start()
    runner.join(timeout=60)
    assert not runner.is_alive()

    names = _names(record)
    # Once, first, on the loop's own thread.
    assert names.count("before_overlap_loop") == 1 and names[0] == "before_overlap_loop"
    assert threads == [runner.ident]
    # Once per iteration, after the iteration's profiler step and before its scheduling.
    assert names.count("on_iteration") == 3
    assert events.on_iteration.call_args_list == [mock.call(7)] * 3
    for i, name in enumerate(names):
        if name == "on_iteration":
            assert names[i - 1] == "profile_step"
            assert names.index("prepare_and_schedule_batch", i) > i
    without_events = [n for n in names if n not in ("before_overlap_loop", "on_iteration")]
    reference = mock.Mock()
    _executor = _loop_executor(reference, num_retries=2)
    _executor._executor_loop_overlap()
    assert without_events == _names(reference)


# ---------------------------------------------------------------------------- the constructor


def _is_switch(test) -> bool:
    return (
        isinstance(test, ast.Call)
        and getattr(test.func, "id", None) == "get_env_flag"
        and isinstance(test.args[0], ast.Constant)
        and test.args[0].value == SWITCH
    )


def _init_switch_block():
    """The switch block of ``PyExecutor.__init__`` as ``block(self, model_engine)``."""
    source = textwrap.dedent(inspect.getsource(PyExecutor.__init__))
    blocks = [
        node
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.If) and _is_switch(node.test)
    ]
    assert len(blocks) == 1, "the constructor reads the switch in exactly one place"
    function = ast.parse("def block(self, model_engine):\n    pass\n")
    function.body[0].body = blocks
    ast.fix_missing_locations(function)
    namespace = dict(vars(py_executor_module))
    exec(compile(function, py_executor_module.__file__, "exec"), namespace)
    return namespace["block"]


class _RecordingModel:
    """A model whose hooks record every read."""

    def __init__(self, events):
        self.reads = 0
        self._events = events

    @property
    def runtime_hooks(self):
        self.reads += 1
        return mock.Mock(executor_events=self._events)


class _Engine:
    """A model engine that refuses every attribute read but ``model``."""

    def __init__(self, model):
        object.__setattr__(self, "_model", model)
        object.__setattr__(self, "reads", [])

    def __getattribute__(self, name):
        if name in ("_model", "reads", "__dict__", "__class__"):
            return object.__getattribute__(self, name)
        object.__getattribute__(self, "reads").append(name)
        if name == "model":
            return object.__getattribute__(self, "_model")
        raise AttributeError(name)


@pytest.mark.parametrize("value", [None, "0"], ids=["unset", "off"])
def test_constructor_with_switch_off_touches_no_hook_object(monkeypatch, value):
    if value is None:
        monkeypatch.delenv(SWITCH, raising=False)
    else:
        monkeypatch.setenv(SWITCH, value)
    model = _RecordingModel(events=object())
    engine = _Engine(model)
    ex = object.__new__(PyExecutor)

    _init_switch_block()(ex, engine)

    assert engine.reads == [] and model.reads == 0
    assert "_k3_ull_executor_events" not in vars(ex)
    assert ex._k3_ull_executor_events is None  # the class default


def test_constructor_with_switch_on_reads_the_events_once(monkeypatch):
    monkeypatch.setenv(SWITCH, "1")
    events = object()
    model = _RecordingModel(events=events)
    engine = _Engine(model)
    ex = object.__new__(PyExecutor)

    _init_switch_block()(ex, engine)

    assert engine.reads == ["model"] and model.reads == 1
    assert vars(ex)["_k3_ull_executor_events"] is events


def test_constructor_switch_value_is_strict(monkeypatch):
    monkeypatch.setenv(SWITCH, "maybe")
    with pytest.raises(ValueError, match=SWITCH):
        _init_switch_block()(object.__new__(PyExecutor), _Engine(_RecordingModel(object())))


def test_events_of_a_model_without_hooks_raise():
    with pytest.raises(ValueError, match="declares none"):
        hooks.executor_events(object())
    with pytest.raises(ValueError, match="declares none"):
        hooks.executor_events(_RecordingModel(events=None))


# ---------------------------------------------------------------------------- the target's events


def _target_models():
    """The target's text and outer models without their constructors (hooks only)."""
    from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.kimi_k3_nvfp4__sm_107__helix16_moetp16ep1 import (  # noqa: E501
        modeling,
    )

    text = object.__new__(modeling.KimiK3Helix16UllForCausalLM)
    torch.nn.Module.__init__(text)
    outer = object.__new__(modeling.ModelingV2KimiK3Nvfp4Sm107Helix16Moetp16ep1)
    torch.nn.Module.__init__(outer)
    outer.llm = text
    return text, outer


def test_target_declares_the_step_shell_events():
    from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.ops.common import k3_ull_runtime

    text, outer = _target_models()
    events = hooks.executor_events(outer)
    assert isinstance(events, k3_ull_runtime.StepShellEvents)
    # Built once: the executor and the model see the same objects.
    assert outer.runtime_hooks is text.runtime_hooks
    assert hooks.executor_events(outer) is events


_PIN_PROBE = r"""
import json, os, sys, threading
from tensorrt_llm._torch.modeling_v2.models.kimi_k3_vl.ops.common import k3_ull_runtime as rt

other_ready, stop = threading.Event(), threading.Event()
other = threading.Thread(target=lambda: (other_ready.set(), stop.wait()), daemon=True)
other.start()
other_ready.wait()
before = sorted(os.sched_getaffinity(0))
events = rt.StepShellEvents()
result = {"before": before}

def loop_thread():
    events.before_overlap_loop()
    result["own"] = sorted(os.sched_getaffinity(0))
    result["pin"] = None if events.pin is None else events.pin.cpu
    events.on_iteration(rt.PIN_REFRESH_ITERS)

runner = threading.Thread(target=loop_thread)
runner.start()
runner.join()
result["other"] = sorted(os.sched_getaffinity(other.native_id))
result["main"] = sorted(os.sched_getaffinity(0))
result["interval_us"] = int(sys.getswitchinterval() * 1e6 + 0.5)
result["reserved"] = None if events.pin is None else sorted(rt.smt_siblings(events.pin.cpu))
print("PROBE " + json.dumps(result))
stop.set()
"""


def test_step_shell_events_pin_the_loop_thread_and_set_the_switch_interval():
    result = subprocess.run(
        [sys.executable, "-c", _PIN_PROBE], capture_output=True, text=True, timeout=600
    )
    assert result.returncode == 0, result.stderr[-4000:]
    line = [ln for ln in result.stdout.splitlines() if ln.startswith("PROBE ")][-1]
    probe = json.loads(line[len("PROBE ") :])
    # CPython keeps the interval in whole microseconds: 200e-6 s is stored as 199 us.
    assert probe["interval_us"] in (199, 200)
    if probe["pin"] is None:
        # No CPU could be chosen (no visible GPU): the loop thread keeps its affinity.
        assert probe["own"] == probe["before"]
        return
    assert probe["own"] == [probe["pin"]] and probe["pin"] in probe["before"]
    reserved = set(probe["reserved"])
    if set(probe["before"]) - reserved:
        # The other threads leave the reserved core when their affinity allows it.
        assert not reserved & set(probe["other"]) and not reserved & set(probe["main"])
