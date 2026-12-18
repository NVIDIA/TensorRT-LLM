# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TLLM_ADP_SKIP_IDLE_FORWARD=1: a fleet whose ranks hold no real request -- only padding dummies everywhere, as
when every rank's requests park on asynchronous prefix loads and TLLM_ADP_PAD_PENDING_LOAD padded each one -- skips
the forward instead of running one of dummies only (11 % of the context ranks' time in one run).

Covered with the stub executor of test_py_executor.py, no GPU:
* the knob's parsing (attention DP only);
* ``_can_queue`` with the knob: the allgathered row carries this rank's real rows; every rank at 0 -> no queue (all
  idle), one rank with a real row -> the forward runs; without the knob the all-pads fleet forwards as before;
* the iteration a pending-load pad meets an all-idle fleet: the connector's take leaves only the pad, the second check
  skips, ``_finalize_adp_dummy_allocation`` rolls the pad back (no pending-load pad counted, the dummy leaves the
  active requests);
* the verdict line counts the skip as "all idle", not as a veto while a rank had work (the "all idle" part only with
  the knob: without it the line is byte for byte the old one, which test_py_executor_adp_pending_load_pad pins).
Built so the reverse run (the code before the knob) fails on the verdict, not on a name.
"""

import importlib.util
import inspect
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from tensorrt_llm._torch.pyexecutor import py_executor as pe
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests

pytestmark = pytest.mark.cpu_only

_spec = importlib.util.spec_from_file_location(
    "_tpe_stub", Path(__file__).with_name("test_py_executor.py")
)
_tpe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_tpe)
_GEN = _tpe._STATE_GENERATION_IN_PROGRESS
SKIP = "TLLM_ADP_SKIP_IDLE_FORWARD"  # (by name: the reverse run's module has no constant for it)
TAKES_IDLE_SKIP = "idle_skip" in inspect.signature(PyExecutor._can_queue).parameters


class _Fleet:
    """tp_allgather_int64 of this rank's row and the other ranks' (given)."""

    def __init__(self, others):
        self.others = [list(r) for r in others]
        self.rows = None

    def tp_allgather_int64(self, row):
        width = len(row)
        self.rows = [list(row)] + [(r + [0] * width)[:width] for r in self.others]
        return np.array(self.rows, dtype=np.int64)


def _can_queue(ex, batch, on):
    args = (True,) if (on and TAKES_IDLE_SKIP) else ()
    return PyExecutor._can_queue(ex, batch, *args)


def _ex(others):
    return SimpleNamespace(enable_attention_dp=True, dist=_Fleet(others), _head_split=None)


def _pad():
    return SimpleNamespace(is_dummy=True, is_attention_dp_dummy=True, py_from_adp_pad_reserve=False)


def _real():
    return SimpleNamespace(
        is_dummy=False, is_attention_dp_dummy=False, py_from_adp_pad_reserve=False
    )


def _batch(*gen):
    batch = ScheduledRequests()
    batch.generation_requests = list(gen)
    return batch


def test_knob_parsing(monkeypatch):
    knob = getattr(pe, "adp_skip_idle_forward", lambda dp: False)
    monkeypatch.delenv(SKIP, raising=False)
    assert not knob(True)
    monkeypatch.setenv(SKIP, "1")
    assert knob(True) and not knob(False)
    monkeypatch.setenv(SKIP, "yes")
    with pytest.raises(ValueError):
        knob(True)


def test_a_fleet_of_pads_only_does_not_queue_with_the_knob():
    ex = _ex(others=[[1, 0], [1, 0], [1, 0]])  # three peers: one pad each, no real row
    can_queue, here = _can_queue(ex, _batch(_pad()), on=True)
    assert (can_queue, here) == (False, True)
    assert getattr(ex, "_last_all_idle", False) is True
    assert ex.dist.rows[0] == [1, 0]  # this rank's row carries its real rows


def test_one_rank_with_a_real_row_forwards_as_before():
    ex = _ex(others=[[1, 0], [2, 1], [1, 0]])
    assert _can_queue(ex, _batch(_pad()), on=True) == (True, True)
    assert getattr(ex, "_last_all_idle", False) is False
    ex = _ex(others=[[1, 0], [1, 0], [1, 0]])
    assert _can_queue(ex, _batch(_real(), _pad()), on=True) == (True, True)  # this rank's real row


def test_without_the_knob_a_fleet_of_pads_forwards_and_the_row_is_unchanged():
    ex = _ex(others=[[1], [1], [1]])
    assert _can_queue(ex, _batch(_pad()), on=False) == (True, True)
    assert ex.dist.rows[0] == [1]
    ex = _ex(others=[[1], [0], [1]])
    assert _can_queue(ex, _batch(_pad()), on=False) == (False, True)  # an empty rank still vetoes


def _parking_rank():
    stub = _tpe._StubADPExecutor()
    for helper in (
        "_count_schedulable_active_requests",
        "_has_adp_dummy_kv_capacity",
        "_should_skip_dummy_for_benchmark_disagg",
    ):
        setattr(stub, helper, types.MethodType(getattr(PyExecutor, helper), stub))
    req = _tpe._make_adp_request(_GEN, request_id=10)
    stub.active_requests = [req]
    stub.expected_num_active_requests = 1
    stub._adp_pad_pending_load = True
    stub._kv_connector_moves_kv = True
    stub.kv_connector_manager = Mock()
    stub.kv_connector_manager.count_scheduled_requests_pending_load.return_value = 1
    batch = ScheduledRequests()
    batch.context_requests_chunking = [req]
    return stub, batch


def test_a_pending_load_pad_in_an_all_idle_fleet_is_rolled_back_not_forwarded():
    stub, batch = _parking_rank()
    PyExecutor._pad_empty_attention_dp_batch(stub, batch)
    dummy = batch.generation_requests[0]
    assert dummy.py_pending_load_pad is True and dummy in stub.active_requests
    stub.dist = _Fleet(others=[[1, 0], [1, 0], [1, 0]])
    stub._head_split = None
    batch.context_requests_chunking = []  # the connector's take: the request parks, the pad remains
    can_queue, _ = _can_queue(stub, batch, on=True)
    PyExecutor._finalize_adp_dummy_allocation(stub, can_queue)
    assert can_queue is False  # behaviour first (the reverse run forwards the pads here)
    assert dummy not in stub.active_requests and getattr(stub, "_adp_pending_load_pads", 0) == 0


class _Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def test_the_verdict_line_counts_an_all_idle_skip_apart_from_a_veto_with_work(monkeypatch):
    clock, infos = _Clock(), []
    monkeypatch.setattr(pe.time, "monotonic", clock)
    monkeypatch.setattr(pe.logger, "info", lambda msg, *a, **k: infos.append(msg))
    ex = SimpleNamespace(
        _adp_verdict_report_s=60.0,
        active_requests=[],
        _last_tp_batch_sizes=None,
        enable_attention_dp=True,
        dist=_Fleet(others=[[1, 0], [1, 0], [1, 0]]),
        _head_split=None,
        _adp_skip_idle_forward=True,
    )
    batch = _batch(_pad())
    can_queue, _ = _can_queue(ex, batch, on=True)
    PyExecutor._note_forward_verdict(ex, batch, True, can_queue)
    clock.t += 1.0
    PyExecutor._note_forward_verdict(ex, ScheduledRequests(), True, True)
    clock.t += 60.0
    PyExecutor._note_forward_verdict(ex, ScheduledRequests(), True, True)
    line = infos[-1]
    assert "vetoed 1 (first check 0, after the async-load removal 1;" in line, (
        line
    )  # behaviour first: skipped
    assert "all idle 1; 0 while a rank had work, 0.0 s of" in line  # not a wasted veto
    assert ex._adp_verdicts.get("veto_work", 0) == 0
