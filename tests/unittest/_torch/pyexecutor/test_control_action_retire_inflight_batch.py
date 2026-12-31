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
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import KVCacheV2Scheduler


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

    model_engine: SimpleNamespace
    scheduler: KVCacheV2Scheduler
    kv_cache_transceiver = None
    _handle_control_request = PyExecutor._handle_control_request
    _flush_staged_responses = PyExecutor._flush_staged_responses
    _staged_responses = None
    _control_drain_ready = PyExecutor._control_drain_ready
    _progress_role_switch = PyExecutor._progress_role_switch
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
        self._role_switch_result = Future()
        self._role_switch_deadline = time.monotonic() + 60
        self._control_drain_transfer_deadline = None
        self.control_request_barrier = _RecordingEvent(self.order, "barrier")
        self.control_action_done = threading.Event()
        self.control_action_done.set()  # the action completes immediately
        self.hang_detector = _NoHangDetector()
        self._active_control_id = None
        self.dwdp_manager = None
        self.disagg = SimpleNamespace(has_retiring_gen_receives=False)

    def _has_scheduler_transfer_holds(self):
        return False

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

    def test_role_switch_never_bypasses_a_transfer(self, cuda_sync):
        ex = _ControlExecutor(drain=True, transfers=1)
        ex.control_requests[0].role_switch = ("GENERATION", 1, False)
        ex._control_drain_transfer_deadline = time.monotonic() - 1
        ex.dist = SimpleNamespace(rank=0, tp_allgather=lambda vote: [vote, (True, False)])
        ex._handle_control_request()
        assert not ex._role_switch_result.done()
        ex._transfers = 0
        ex.dist.tp_allgather = lambda vote: [vote, (False, False)]
        ex._handle_control_request()
        assert not ex._role_switch_result.done()
        ex._role_switch_deadline = time.monotonic() - 1
        ex._handle_control_request()
        assert ex._role_switch_result.result(timeout=0) is None
        assert not ex.control_requests and not ex.order and not cuda_sync

    def test_profile_switch_deadline_during_retirement(self, cuda_sync):
        from tensorrt_llm._torch.disaggregation.transceiver import KvCacheTransceiverV2

        ex = _ControlExecutor(drain=True)
        transport = MagicMock(spec=KvCacheTransceiverV2)
        ex.kv_cache_transceiver = transport
        ex.control_requests[0].role_switch = ("GENERATION", 1, False)
        ex.dist = SimpleNamespace(rank=0, tp_allgather=lambda item: [item, item])

        def retire():
            ex._role_switch_deadline = time.monotonic() - 1

        ex._retire_inflight_batch_for_control = retire
        ex._handle_control_request()
        ex._handle_control_request()
        transport.prepare_profile_switch.assert_not_called()
        assert ex._role_switch_result.result(timeout=0) is None
        assert not ex.control_requests

    @pytest.mark.parametrize(
        "size,adp,mismatch",
        [(2, True, "profile_name"), (2, True, None), (8, False, None), (8, False, "attention_tp")],
    )
    def test_profile_switch_requires_matching_rank_receipts(
        self, monkeypatch, cuda_sync, size, adp, mismatch
    ):
        from tensorrt_llm._torch.disaggregation.transceiver import KvCacheTransceiverV2
        from tensorrt_llm.llmapi.worker_profiles import ExecutionProfile

        ex = _ControlExecutor(drain=True)
        transport = MagicMock(spec=KvCacheTransceiverV2)
        ex.kv_cache_transceiver = transport
        ex.scheduler = object.__new__(KVCacheV2Scheduler)
        ex.scheduler.max_num_requests = 64
        ex.enable_attention_dp = True
        dummy = SimpleNamespace(py_request_id=(1 << 64) - 1)
        history = {dummy.py_request_id}

        def prepare_role_switch():
            assert not history
            return {}

        ex.model_engine = SimpleNamespace(
            model=SimpleNamespace(
                prepare_role_switch=prepare_role_switch, release_request_state=history.remove
            ),
            cuda_graph_runner=SimpleNamespace(padding_dummy_requests={0: dummy}),
            _layout_runners={True: object(), False: object()},
        )
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(
            torch.cuda, "get_device_properties", lambda _: SimpleNamespace(uuid="gpu")
        )

        def gather(item):
            if isinstance(item, dict):
                receipts = [dict(item, rank=i) for i in range(size)]
                if mismatch == "profile_name":
                    receipts[-1]["profile_name"] = "wrong"
                elif mismatch == "attention_tp":
                    receipts[-1]["attention_tp"] = 2
                return receipts
            return [item] * size

        def activate(adp, epoch):
            ex.enable_attention_dp = adp
            return dict(
                attention_tp=size, attention_heads=8, attention_dp_rank=0, context_endpoint="ctx"
            )

        ex.dist = SimpleNamespace(rank=0, world_size=size, tp_size=size, tp_allgather=gather)
        monkeypatch.setattr(ex, "_change_attention_layout", activate, raising=False)
        target = ExecutionProfile("gen", "GENERATION", adp, 32, 1024)
        ex.control_requests[0].role_switch = (target, 1, True)
        # The final batch can publish a write after the first idle vote.
        transport.is_forward_hot_reload_idle.side_effect = [True, False, True, True]
        ex._handle_control_request()
        assert not ex._role_switch_result.done()
        transport.prepare_profile_switch.assert_not_called()
        assert ex.scheduler.max_num_requests == 64
        if mismatch == "attention_tp":
            with pytest.raises(RuntimeError, match="Inconsistent attention activation"):
                ex._handle_control_request()
            transport.publish_attention_endpoint.assert_not_called()
            transport.finish_profile_switch.assert_not_called()
            return
        ex._handle_control_request()
        transport.prepare_profile_switch.assert_called_once()
        assert 0 < transport.prepare_profile_switch.call_args.args[0] <= 60
        if mismatch is None:
            transport.finish_profile_switch.assert_called_once()
            assert len(ex._role_switch_result.result(timeout=0)) == size
            if not target.enable_attention_dp:
                transport.publish_attention_endpoint.assert_called_once_with("ctx")
            assert ex.scheduler.max_num_requests == 32
        else:
            transport.finish_profile_switch.assert_not_called()
            with pytest.raises(RuntimeError, match="Admission closed"):
                ex._role_switch_result.result(timeout=0)
        assert ex.order == ["retire", "retire"]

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


if __name__ == "__main__":
    pytest.main([__file__])
