# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Control actions fire at a quiescent, lockstep step boundary.

``_handle_control_request`` runs on the executor-loop thread at a point every
rank reaches in the same iteration. Before it yields to the action it retires
the overlap loop's in-flight ``previous_batch`` (``_retire_inflight_batch_for_control``)
with the same attention-DP gathers on every rank, whether or not the rank has
a batch, so nothing consumes that batch later from a per-rank code path (that
deadlocked attention-DP context engines at an in-flight weight update). With
``drain=True`` the attention-DP ranks additionally vote so that no rank fires
alone.
"""

import contextlib
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor


def _batch():
    batch = MagicMock(name="previous_batch")
    batch.multistep_prefix = ()
    batch.scheduled_requests.all_requests.return_value = ["r1", "r2"]
    return batch


class _Rank:
    """Records what the retirement helper does on one rank."""

    _commit_overlap_samples = PyExecutor._commit_overlap_samples
    _retire_inflight_batch_for_control = PyExecutor._retire_inflight_batch_for_control

    def __init__(
        self,
        *,
        previous_batch,
        pp_size=1,
        overlap=True,
        early_first_token=False,
    ):
        self.dist = MagicMock(pp_size=pp_size, world_size=8)
        self.disable_overlap_scheduler = not overlap
        self.previous_batch = previous_batch
        self.speculation_gate = None
        self.enable_early_first_token_response = early_first_token
        self.has_previous_draft_tokens = True
        self.perf_manager = MagicMock()
        self.iter_counter = 7
        self.calls = []
        self.gathers = 0  # attention-DP collectives this rank takes part in
        self.unprocessed_reports = []

    def _report_unprocessed_context(self, batch):
        self.unprocessed_reports.append(batch)

    def _update_requests(self, sample_state):
        self.calls.append("update_requests")

    def _send_kv_async(self, requests):
        self.calls.append("send_kv_async")

    def _emit_first_token_responses(self, scheduled_requests):
        self.calls.append("first_token")
        self.gathers += 1

    def _flush_pending_transfer_responses(self):
        self.calls.append("flush")
        self.gathers += 1  # gathers whenever attention-DP is on

    def _commit_kv_cache_stats(self, scheduled_requests):
        self.calls.append("commit_stats")

    def _wait_for_model_engine_input_copy(self):
        self.calls.append("wait_input_copy")

    def _process_previous_batch(self, current_batch=None, *, scheduled_next=None):
        self.calls.append("process_previous_batch")
        self.gathers += 1  # _handle_responses -> one _enqueue_responses gather

    def _enqueue_responses(self, responses):
        assert responses == []
        self.calls.append("enqueue_empty")
        self.gathers += 1


class TestRetireInflightBatch:
    def test_rank_with_batch_follows_the_loop_tail_order(self):
        rank = _Rank(previous_batch=_batch())

        rank._retire_inflight_batch_for_control()

        assert rank.calls == [
            "update_requests",
            "send_kv_async",
            "flush",
            "commit_stats",
            "wait_input_copy",
            "process_previous_batch",
        ]
        assert rank.previous_batch is None
        # The retired batch no longer holds context requests back from preemption.
        assert rank.unprocessed_reports == [None]
        rank.perf_manager.compute_batch_gpu_times.assert_called_once_with(["r1", "r2"])
        assert rank.has_previous_draft_tokens is False


class _RecordingEvent(threading.Event):
    def __init__(self, log, name):
        super().__init__()
        self._log = log
        self._name = name

    def set(self):
        self._log.append(self._name)
        super().set()


class _NoHangDetector:
    def pause(self):
        return contextlib.nullcontext()


class _PendingLoadsConnector:
    def has_pending_loads(self):
        return True


class _ControlExecutor:
    """Stand-in for PyExecutor around _handle_control_request."""

    _handle_control_request = PyExecutor._handle_control_request
    _flush_staged_responses = PyExecutor._flush_staged_responses
    _staged_responses = None
    _control_drain_ready = PyExecutor._control_drain_ready
    _has_pending_connector_transfers = PyExecutor._has_pending_connector_transfers
    _has_pending_context_retirement = PyExecutor._has_pending_context_retirement
    _pop_sleep_wakeup_abort = PyExecutor._pop_sleep_wakeup_abort
    _dist_size = staticmethod(PyExecutor._dist_size)

    def __init__(self, *, drain, active=(), transfers=0, connector=None):
        self.order = []
        self._staged_retirements = []
        self._response_channel = SimpleNamespace(deliver=self.order.append)
        self.control_requests = [SimpleNamespace(control_requires_drain=drain, control_id="c1")]
        self.active_requests = list(active)
        self.waiting_queue = []
        self.enable_attention_dp = False
        self.kv_connector_manager = connector
        self.dist = SimpleNamespace(world_size=1, pp_size=1, tp_size=1)
        self._transfers = transfers
        self._control_drain_transfer_deadline = None
        self.control_request_barrier = _RecordingEvent(self.order, "barrier")
        self.control_action_done = threading.Event()
        self.control_action_done.set()  # the action completes immediately
        self.hang_detector = _NoHangDetector()
        self._active_control_id = None
        self.dwdp_manager = None
        self.disagg = SimpleNamespace(has_retiring_gen_receives=False)

    def _num_inflight_kv_transfers(self):
        return self._transfers

    def _retire_inflight_batch_for_control(self):
        self.order.append("retire")


@pytest.fixture
def cuda_sync(monkeypatch):
    log = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: log.append("cuda_sync"))
    return log


class TestHandleControlRequest:
    def test_in_flight_action_retires_the_batch_before_releasing_the_barrier(self, cuda_sync):
        ex = _ControlExecutor(drain=False, active=["busy"])
        ex._staged_responses = [(42, "final", None)]

        ex._handle_control_request()

        assert cuda_sync == ["cuda_sync"]
        assert ex.order == ["retire", [(42, "final", None)], "barrier"]
        assert ex.control_requests == []

    def test_drain_waits_for_pending_connector_loads(self, cuda_sync):
        ex = _ControlExecutor(drain=True, connector=_PendingLoadsConnector())

        ex._handle_control_request()

        # A KV connector's pending loads hold the drain, with no deadline.
        assert ex.order == [] and cuda_sync == []
        assert len(ex.control_requests) == 1
        assert ex._control_drain_transfer_deadline is None

    def test_drain_transfer_deadline_arms_once_then_fires(self):
        ex = _ControlExecutor(drain=True, transfers=1)

        assert ex._control_drain_ready(1) is False
        armed = ex._control_drain_transfer_deadline
        assert armed is not None and armed > time.monotonic()
        assert ex._control_drain_ready(1) is False
        assert ex._control_drain_transfer_deadline == armed  # not re-armed while waiting
        ex._control_drain_transfer_deadline = time.monotonic() - 1.0  # the deadline passed
        assert ex._control_drain_ready(1) is True  # fires anyway, with a warning
        assert ex._control_drain_ready(0) is True
        ex.active_requests = ["busy"]
        assert ex._control_drain_ready(0) is False
        assert ex._control_drain_transfer_deadline is None


class TestControlActionShutdownDeadlock:
    """control_action() and _sleep_wakeup_listener_loop() wake promptly on loop crash or shutdown."""

    @staticmethod
    def _make_stub(*, rank: int = 0, wait_entered: threading.Event | None = None) -> PyExecutor:
        from tensorrt_llm._torch.pyexecutor.executor_request_queue import ExecutorRequestQueue
        from tensorrt_llm._torch.pyexecutor.py_executor import _ControlBarrierEvent

        class _SignalingCondition(threading.Condition):
            def wait(self, timeout=None):
                if wait_entered is not None:
                    wait_entered.set()
                return super().wait(timeout=timeout)

        dist = SimpleNamespace(rank=rank, tp_size=1, pp_size=1, cp_size=1, world_size=1)
        queue = ExecutorRequestQueue(
            dist=dist,
            max_batch_size=4,
            enable_iter_perf_stats=False,
            batch_wait_timeout_ms=0.0,
        )
        ex = object.__new__(PyExecutor)
        ex.dist = dist
        ex.executor_request_queue = queue
        ex._control_action_lock = threading.Lock()
        ex._control_barrier_cond = _SignalingCondition()
        ex.control_request_barrier = _ControlBarrierEvent(ex._control_barrier_cond)
        ex.control_action_done = threading.Event()
        ex.shutdown_event = threading.Event()
        ex.is_shutdown = False
        ex._event_loop_error = None
        ex._intake_window = threading.Event()
        ex._stage_responses = False
        ex._response_channel = None
        ex.num_micro_batches = 0
        ex._executor_events = None
        ex._event_loop_completed = False
        ex.checkpoint = SimpleNamespace(session_id="ckpt-1")
        ex._active_control_id = None
        ex.device_id = 0
        return ex

    def test_control_action_unblocks_when_event_loop_crashes_mid_drain(self):
        from tensorrt_llm._torch.pyexecutor.executor_request_queue import RequestAdmissionState

        entered_wait = threading.Event()
        ex = self._make_stub(wait_entered=entered_wait)
        ex.executor_request_queue.begin_sleep_transition(("kv_cache",))
        outcome: list[BaseException | str] = []

        def caller() -> None:
            try:
                with ex.control_action(drain=True):
                    outcome.append("entered")
            except BaseException as exc:  # noqa: BLE001
                outcome.append(exc)

        t = threading.Thread(target=caller, daemon=True)
        t.start()
        assert entered_wait.wait(timeout=2.0)

        boom = RuntimeError("CUDA out of memory while draining")
        ex._event_loop_error = boom
        ex._executor_loop_cleanup()

        t.join(timeout=2.0)
        assert not t.is_alive()
        assert len(outcome) == 1 and isinstance(outcome[0], RuntimeError)
        assert outcome[0].__cause__ is boom
        assert not ex.control_request_barrier.is_set()
        assert not ex._control_action_lock.locked()
        assert ex.executor_request_queue.get_admission_state() is RequestAdmissionState.FAILED

    def test_control_action_rejects_after_shutdown(self):
        from tensorrt_llm._torch.pyexecutor.executor_request_queue import RequestAdmissionState

        ex = self._make_stub()
        ex.executor_request_queue.begin_sleep_transition(("kv_cache",))
        ex.executor_request_queue.enqueue_shutdown_request()
        ex._executor_loop_cleanup()

        with pytest.raises(RuntimeError, match="shut down"):
            with ex.control_action(drain=True):
                pass
        assert not ex._control_action_lock.locked()
        assert ex.executor_request_queue.get_admission_state() is RequestAdmissionState.FAILED

        # Checkpoint owner also fails its checkpoint transition on stopped loop.
        ex_ckpt = self._make_stub()
        failed_ckpt: list[bool] = []
        ex_ckpt.executor_request_queue.fail_checkpoint = lambda: failed_ckpt.append(True)
        ex_ckpt.executor_request_queue.enqueue_shutdown_request()
        ex_ckpt._executor_loop_cleanup()

        with pytest.raises(RuntimeError, match="shut down"):
            with ex_ckpt.control_action(drain=True, checkpoint_owner=ex_ckpt.checkpoint):
                pass
        assert failed_ckpt == [True]
        assert not ex_ckpt._control_action_lock.locked()

    def test_control_action_fails_transition_when_enqueue_rejects_inactive_queue(self):
        from tensorrt_llm._torch.pyexecutor.executor_request_queue import RequestAdmissionState

        ex = self._make_stub()
        ex.executor_request_queue.begin_sleep_transition(("kv_cache",))
        ex.executor_request_queue.enqueue_shutdown_request()

        with pytest.raises(RuntimeError, match="inactive|shut-down"):
            with ex.control_action(drain=True):
                pass
        assert not ex._control_action_lock.locked()
        assert ex.executor_request_queue.get_admission_state() is RequestAdmissionState.FAILED

    def test_enqueue_control_request_rejects_inactive_queue(self):
        from tensorrt_llm._torch.pyexecutor.executor_request_queue import ExecutorRequestQueue

        queue = ExecutorRequestQueue(
            dist=SimpleNamespace(rank=0),
            max_batch_size=4,
            enable_iter_perf_stats=False,
            batch_wait_timeout_ms=0.0,
        )
        queue.enqueue_shutdown_request()
        with pytest.raises(RuntimeError, match="inactive|shut-down"):
            queue.enqueue_control_request(drain=True)

    def test_sleep_wakeup_listener_unblocks_when_event_loop_crashes(self):
        from tensorrt_llm._torch.pyexecutor.py_executor import _SleepWakeupAction

        entered_wait = threading.Event()
        ex = self._make_stub(rank=1, wait_entered=entered_wait)
        acks: list[dict] = []
        messages = iter(
            [
                {"action": _SleepWakeupAction.SLEEP, "tags": ("kv_cache",), "op_id": "op-1"},
                {"action": _SleepWakeupAction.SHUTDOWN},
            ]
        )

        class _FakeComm:
            def recv(self, *args, **kwargs):
                return next(messages)

            def send(self, obj, *args, **kwargs):
                acks.append(obj)

        ex._sleep_wakeup_comm = _FakeComm()

        t = threading.Thread(target=ex._sleep_wakeup_listener_loop, daemon=True)
        t.start()
        assert entered_wait.wait(timeout=2.0)

        ex._event_loop_error = RuntimeError("rank 1 OOM")
        ex._executor_loop_cleanup()

        t.join(timeout=2.0)
        assert not t.is_alive()
        assert len(acks) == 2
        assert acks[0]["status"] == "error"
        assert "rank 1 OOM" in acks[0]["error"]
        assert acks[1]["phase"] == _SleepWakeupAction.SHUTDOWN


if __name__ == "__main__":
    pytest.main([__file__])
