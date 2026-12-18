# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""PyExecutor dispatches, at the top of an iteration, the bind-time-prefetch prefix loads whose batch start did not run
(scheduler TRTLLM_SCHED_BIND_PREFETCH), exactly as a vetoed batch start does, and does nothing otherwise; engaged only
when the scheduler accepted bind-time prefetch."""

import inspect
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests

pytestmark = pytest.mark.cpu_only


def _executor(enabled, undispatched):
    ex = PyExecutor.__new__(PyExecutor)
    calls = []
    worker = SimpleNamespace(start_load_kv=lambda stream: calls.append("start_load_kv"))

    def build(batch, kv_cache_manager):
        assert isinstance(batch, ScheduledRequests) and batch.batch_size == 0
        assert kv_cache_manager is ex.kv_cache_manager
        calls.append("build")

    ex.kv_connector_manager = SimpleNamespace(
        capacity_only=False,
        build_scheduler_output=build,
        worker=worker,
        has_undispatched_prefix_loads=lambda: undispatched,
        handle_metadata=lambda: calls.append("handle_metadata"),
        mark_prefix_loads_dispatched=lambda: calls.append("mark_prefix_loads_dispatched"),
        revert_unforwarded_saves=lambda: calls.append("revert_unforwarded_saves"),
    )

    ex.kv_cache_manager = SimpleNamespace()
    if enabled is not None:
        ex._parked_load_dispatch = enabled
        ex._parked_load_dispatch_logged = False
    return ex, calls


def test_dispatch_only_runs_the_vetoed_batch_start_sequence(monkeypatch):
    monkeypatch.setattr("torch.cuda.current_stream", Mock(return_value=None))
    ex, calls = _executor(True, True)
    ex._dispatch_parked_prefix_loads()
    assert calls == [
        "build",
        "handle_metadata",
        "mark_prefix_loads_dispatched",
        "start_load_kv",
        "revert_unforwarded_saves",
    ]


@pytest.mark.parametrize("enabled,undispatched", [(False, True), (True, False), (None, True)])
def test_dispatch_only_is_a_no_op_otherwise(monkeypatch, enabled, undispatched):
    monkeypatch.setattr("torch.cuda.current_stream", Mock(return_value=None))
    ex, calls = _executor(enabled, undispatched)
    ex._dispatch_parked_prefix_loads()
    assert calls == []


@pytest.mark.parametrize(
    "connector,prefetch,engaged",
    [
        (True, False, False),
        (True, True, True),  # bind-time prefetch accepted by the scheduler
        (False, True, False),  # no connector: nothing parks outside a batch
        (True, "truthy-but-not-True", False),
    ],
)
def test_dispatch_engagement(connector, prefetch, engaged):
    scheduler = SimpleNamespace(_bind_prefetch=prefetch)
    manager = SimpleNamespace() if connector else None
    assert PyExecutor._parked_load_dispatch_engaged(manager, scheduler) is engaged
    # a scheduler without the attribute (another scheduler class) never engages it
    assert PyExecutor._parked_load_dispatch_engaged(manager, SimpleNamespace()) is False


def test_init_decides_engagement_after_the_scheduler_is_set():
    """__init__'s decision line reads self.scheduler and the kv_connector_manager parameter, so
    it must come after the scheduler is assigned; both names exist where it runs (a constructor NameError is invisible
    to executors built without __init__)."""
    src = inspect.getsource(PyExecutor.__init__)
    assign = src.index("self.scheduler = scheduler")
    call = src.index("self._parked_load_dispatch = self._parked_load_dispatch_engaged(")
    assert assign < call
    assert "kv_connector_manager, self.scheduler)" in src[call : call + 160]
    assert "kv_connector_manager" in inspect.signature(PyExecutor.__init__).parameters
