# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The executor's native-stack watchdog (TLLM_EXECUTOR_NATIVE_WATCHDOG_S): off by default; on, it
enables faulthandler for all threads once, re-arms dump_traceback_later every iteration, logs one INFO line, and the
event-loop wrapper cancels it on exit."""

import faulthandler
from types import SimpleNamespace

from tensorrt_llm._torch.pyexecutor import py_executor as py_executor_module
from tensorrt_llm._torch.pyexecutor.py_executor import NATIVE_WATCHDOG_ENV, PyExecutor


def _executor(seconds):
    executor = object.__new__(PyExecutor)
    executor._native_watchdog_s = seconds
    executor._native_watchdog_armed = False
    executor.dist = SimpleNamespace(rank=3)
    return executor


def _record(monkeypatch):
    calls = []
    monkeypatch.setattr(faulthandler, "enable", lambda **kw: calls.append(("enable", kw)))
    monkeypatch.setattr(
        faulthandler, "dump_traceback_later", lambda *a, **kw: calls.append(("later", a, kw))
    )
    monkeypatch.setattr(
        faulthandler, "cancel_dump_traceback_later", lambda: calls.append(("cancel",))
    )
    infos = []
    monkeypatch.setattr(
        py_executor_module.logger, "info", lambda msg, *a, **k: infos.append(str(msg))
    )
    return calls, infos


def test_off_by_default_does_nothing(monkeypatch):
    calls, infos = _record(monkeypatch)
    executor = _executor(0.0)
    for _ in range(3):
        executor._arm_native_watchdog()
    executor._disarm_native_watchdog()
    assert calls == [] and infos == []


def test_without_init_attributes_it_is_off(monkeypatch):
    calls, _ = _record(monkeypatch)
    executor = object.__new__(PyExecutor)  # unit-test harnesses build executors without __init__
    executor._arm_native_watchdog()
    executor._disarm_native_watchdog()
    assert calls == []


def test_on_enables_once_rearms_every_iteration_and_cancels(monkeypatch):
    calls, infos = _record(monkeypatch)
    executor = _executor(240.0)
    for _ in range(3):
        executor._arm_native_watchdog()
    assert calls[0] == ("enable", {"all_threads": True})
    assert [c for c in calls if c[0] == "enable"] == [calls[0]]
    assert [c for c in calls if c[0] == "later"] == [
        ("later", (240.0,), {"repeat": False, "exit": False})
    ] * 3
    executor._disarm_native_watchdog()
    assert calls[-1] == ("cancel",)
    assert len([m for m in infos if NATIVE_WATCHDOG_ENV in m]) == 1
