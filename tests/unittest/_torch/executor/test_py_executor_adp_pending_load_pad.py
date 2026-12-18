# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The attention-DP pending-load pad and the per-rank forward-verdict counters of PyExecutor.

A rank whose whole scheduled batch the KV connector will park on asynchronous prefix loads used to reach the second
``can_queue`` check with an empty batch and veto every rank's forward. With ``TLLM_ADP_PAD_PENDING_LOAD=1``,
``_pad_empty_attention_dp_batch`` pads such a rank (before the first check, as it pads an empty batch), so the batch
keeps the generation dummy after the connector takes the parked requests out. Covered with the stub executor of
test_py_executor.py:

* padded only when EVERY scheduled request will park (count from the connector), never when one still computes, never
  with the switch off or without a KV-moving connector; the pad is the existing empty-batch pad (same dummy call,
  pending roll-back handle, active request); first use logs one INFO line and counts;
* after the connector's take the batch holds exactly the dummy, so ``batch_size`` is 1 on this rank;
* ``_note_forward_verdict``: veto kinds, the vetoed-with-work wall, the empty-rank reasons, the ctx-step waiting counts,
  the per-period INFO line and its reset; off when the period is 0.
No GPU required.
"""

import importlib.util
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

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
DUMMY = pe.ATTENTION_DP_DUMMY_REQUEST_ID


def _rank(parked, scheduled, *, on=True, moves_kv=True):
    """A rank with `scheduled` context requests in its batch, `parked` of which the connector will park."""
    stub = _tpe._StubADPExecutor()
    for helper in (
        "_count_schedulable_active_requests",
        "_has_adp_dummy_kv_capacity",
        "_should_skip_dummy_for_benchmark_disagg",
    ):
        setattr(stub, helper, types.MethodType(getattr(PyExecutor, helper), stub))
    reqs = [_tpe._make_adp_request(_GEN, request_id=10 + i) for i in range(scheduled)]
    stub.active_requests = list(reqs)
    stub.expected_num_active_requests = 1
    stub._adp_pad_pending_load = on
    stub._kv_connector_moves_kv = moves_kv
    stub.kv_connector_manager = Mock()
    stub.kv_connector_manager.count_scheduled_requests_pending_load.return_value = parked
    batch = ScheduledRequests()
    batch.context_requests_chunking = list(reqs)
    return stub, batch, reqs


def test_a_rank_whose_whole_batch_parks_is_padded_like_an_empty_batch(monkeypatch):
    infos = []
    monkeypatch.setattr(pe.logger, "info", lambda msg, *a, **k: infos.append(msg))
    stub, batch, reqs = _rank(parked=1, scheduled=1)
    PyExecutor._pad_empty_attention_dp_batch(stub, batch)
    assert len(stub.add_dummy_calls) == 1
    assert stub.add_dummy_calls[0]["is_gen"] is True and stub.add_dummy_calls[0]["request_ids"] == [
        DUMMY
    ]
    dummy = batch.generation_requests[0]
    assert dummy.is_attention_dp_dummy is True and dummy in stub.active_requests
    assert stub._pending_adp_dummy_request is dummy
    assert dummy.py_pending_load_pad is True
    # Counted once the fleet forwards with it.
    assert getattr(stub, "_adp_pending_load_pads", 0) == 0
    PyExecutor._finalize_adp_dummy_allocation(stub, True)
    assert stub._adp_pending_load_pads == 1
    # The connector's take removes the parked request: the dummy keeps the rank's batch non-empty.
    batch.context_requests_chunking = []
    assert batch.batch_size == 1
    assert sum("pending-load pad" in m for m in infos) == 1
    # A second use counts but does not log again.
    stub2_batch = ScheduledRequests()
    stub2_batch.context_requests_chunking = list(reqs)
    stub.active_requests.remove(dummy)
    PyExecutor._pad_empty_attention_dp_batch(stub, stub2_batch)
    PyExecutor._finalize_adp_dummy_allocation(stub, True)
    assert stub._adp_pending_load_pads == 2
    assert sum("pending-load pad" in m for m in infos) == 1


@pytest.mark.parametrize(
    "parked, scheduled, on, moves_kv",
    [
        (1, 2, True, True),  # one request still computes
        (0, 1, True, True),  # nothing parks
        (1, 1, False, True),  # switch off
        (1, 1, True, False),  # no KV-moving connector
    ],
)
def test_no_pad_unless_every_scheduled_request_parks(parked, scheduled, on, moves_kv):
    stub, batch, _ = _rank(parked, scheduled, on=on, moves_kv=moves_kv)
    PyExecutor._pad_empty_attention_dp_batch(stub, batch)
    assert stub.add_dummy_calls == []
    assert batch.generation_requests == []
    assert stub._pending_adp_dummy_request is None


def test_an_empty_batch_pad_is_not_counted_as_a_pending_load_pad():
    stub, batch, _ = _rank(parked=0, scheduled=1)
    batch.context_requests_chunking = []
    PyExecutor._pad_empty_attention_dp_batch(stub, batch)
    PyExecutor._finalize_adp_dummy_allocation(stub, True)
    assert getattr(stub, "_adp_pending_load_pads", 0) == 0


def test_switch_off_never_asks_the_connector():
    stub, batch, _ = _rank(parked=1, scheduled=1, on=False)
    PyExecutor._pad_empty_attention_dp_batch(stub, batch)
    stub.kv_connector_manager.count_scheduled_requests_pending_load.assert_not_called()


def test_an_empty_batch_is_padded_as_before_without_asking_the_connector():
    stub, batch, _ = _rank(parked=0, scheduled=1)
    batch.context_requests_chunking = []
    PyExecutor._pad_empty_attention_dp_batch(stub, batch)
    assert len(batch.generation_requests) == 1
    stub.kv_connector_manager.count_scheduled_requests_pending_load.assert_not_called()
    assert getattr(stub, "_adp_pending_load_pads", 0) == 0


# ---- _note_forward_verdict ----


def _req(dummy=False, parked=False, chunk=0):
    return SimpleNamespace(
        is_attention_dp_dummy=dummy,
        is_disagg_generation_transmission_in_progress=parked,
        context_chunk_size=chunk,
    )


class _Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


@pytest.fixture
def verdicts(monkeypatch):
    clock, infos = _Clock(), []
    monkeypatch.setattr(pe.time, "monotonic", clock)
    monkeypatch.setattr(pe.logger, "info", lambda msg, *a, **k: infos.append(msg))
    ex = SimpleNamespace(_adp_verdict_report_s=60.0, active_requests=[], _last_tp_batch_sizes=None)
    return ex, clock, infos


def _verdict(ex, sizes, batch, first, final):
    ex._last_tp_batch_sizes = sizes
    PyExecutor._note_forward_verdict(ex, batch, first, final)


def test_veto_kinds_wall_reasons_and_waiting_steps_are_reported_then_reset(verdicts):
    ex, clock, infos = verdicts
    empty = ScheduledRequests()
    # 1. vetoed after the async-load removal: this rank emptied, another rank had work.
    ex.active_requests = [_req(parked=True)]
    _verdict(ex, [0, 3], empty, True, False)
    # 2. 0.5 s later: a forward with a 4,096-token chunk here and one request parked on a load.
    clock.t += 0.5
    running = _req(chunk=4096)
    ex.active_requests = [running, _req(parked=True)]
    batch = ScheduledRequests()
    batch.context_requests_last_chunk = [running]
    _verdict(ex, [1, 1], batch, True, True)
    # 3. 2 s later: the whole fleet idle (first check): a veto, but not a wasted one.
    clock.t += 2.0
    ex.active_requests = []
    _verdict(ex, [0, 0], empty, False, False)
    # 4. 1 s later: first-check veto with work elsewhere while every request here waits on a load.
    clock.t += 1.0
    ex.active_requests = [_req(parked=True), _req(dummy=True)]
    _verdict(ex, [0, 2], empty, False, False)
    # 5. a gen-only forward 3 s later; then the period ends.
    clock.t += 3.0
    ex._adp_pending_load_pads = 4
    _verdict(ex, [1, 1], ScheduledRequests(), True, True)
    assert infos == []
    clock.t += 60.0
    _verdict(ex, [1, 1], ScheduledRequests(), True, True)
    assert len(infos) == 1
    line = infos[0]
    assert (
        "6 iterations; vetoed 3 (first check 2, after the async-load removal 1; 2 while a rank had work"
        in line
    )
    assert "3.5 s of 66.5 s wall" in line  # 0.5 s after #1 + 3.0 s after #4
    assert "pending-load pads 4" in line
    assert (
        "idle 1, async-load admission 1, all parked 1, nothing fitted 0, dummy not scheduled 0"
        in line
    )
    assert (
        "ctx steps 1, 4096 tokens (4096/step), 1 with requests waiting here (1 only on async loads)"
        in line
    )
    assert ex._adp_pending_load_pads == 0
    # reset: the next period starts empty
    clock.t += 61.0
    _verdict(ex, [1, 1], ScheduledRequests(), True, True)
    assert "1 iterations; vetoed 0" in infos[1]


def test_a_rank_with_schedulable_requests_and_nothing_scheduled_is_nothing_fitted(verdicts):
    ex, clock, infos = verdicts
    ex.active_requests = [_req()]
    _verdict(ex, [0, 1], ScheduledRequests(), False, False)
    assert ex._adp_verdicts["empty_nothing_fitted"] == 1
    assert ex._adp_verdicts["veto_work"] == 1


def test_an_unscheduled_pad_dummy_is_told_apart_from_an_idle_rank(verdicts):
    ex, clock, infos = verdicts
    ex.active_requests = [_req(dummy=True)]
    _verdict(ex, [0, 1], ScheduledRequests(), False, False)
    assert ex._adp_verdicts["empty_dummy_not_scheduled"] == 1
    assert "empty_idle" not in ex._adp_verdicts


def test_off_when_the_period_is_zero(verdicts):
    ex, clock, infos = verdicts
    ex._adp_verdict_report_s = 0.0
    _verdict(ex, [0, 1], ScheduledRequests(), False, False)
    assert not hasattr(ex, "_adp_verdicts")
