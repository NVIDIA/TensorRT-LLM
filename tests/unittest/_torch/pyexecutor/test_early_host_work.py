# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""The non-overlap loop's early host work before waiting for the forward pass
(disaggregated context server without attention DP):

* Enqueues incoming requests into ``self.waiting_queue`` non-blockingly and processes
  queued cancellations (keeping ``waiting_queue`` as the single owner of unactivated
  requests — no 3rd request buffer, no early locality-domain placement, no double
  ``_kv_load_tracker.begin_step``).
* Reaps completed context KV sends from earlier iterations.
* Respects ``TLLM_EARLY_HOST_WORK=0``, ``prefix_reservations_enabled``, positive
  ``batch_wait_timeout_ms``, and multi-rank forward/sampling failure convergence.
"""

import datetime
import queue
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from tensorrt_llm._torch.pyexecutor.config_utils import disagg_role
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequestState
from tensorrt_llm._torch.pyexecutor.py_executor import (
    EARLY_HOST_WORK_ENV,
    PyExecutor,
    SamplerWaitError,
    _early_host_work_enabled,
)
from tensorrt_llm.bindings.executor import FinishReason

_DISAGG_ROLE_ENV = "TRTLLM_DISAGG_ROLE"
pytestmark = pytest.mark.cpu_only


class _WaitingQueue(list):
    def add_requests(self, reqs):
        self.extend(reqs)

    def remove_by_ids(self, ids):
        self[:] = [item for item in self if getattr(item, "id", None) not in ids]

    def pop_request(self):
        return self.pop(0)


def _executor(*, batch_wait_timeout_ms: int = 0, prefix_reservations: bool = False):
    executor = object.__new__(PyExecutor)
    executor._early_host_work = True
    executor.active_requests = []
    executor.waiting_queue = _WaitingQueue()
    executor.control_requests = []
    executor.canceled_req_ids = []
    executor.is_shutdown = False
    executor._is_warmup = False
    executor.enable_attention_dp = False
    executor.kv_cache_transceiver = object()
    executor.kv_connector_manager = (
        SimpleNamespace(prefix_reservations_enabled=True) if prefix_reservations else None
    )
    executor.executor_request_queue = SimpleNamespace(batch_wait_timeout_ms=batch_wait_timeout_ms)
    executor.dist = SimpleNamespace(rank=0, world_size=1, tp_size=1, cp_size=1)
    executor._disagg_coordinator = MagicMock()
    executor._disagg_coordinator.requires_gen_cancellation_consensus = False
    executor._fetch_and_enqueue_requests = MagicMock()
    executor._cancel_queued_requests = MagicMock()
    return executor


@pytest.mark.parametrize(
    "role,attention_dp,env_val,enabled",
    [
        ("context", False, None, True),
        ("context", False, "1", True),
        ("context", False, "0", False),
        ("context", True, "1", False),
        ("generation", False, "1", False),
    ],
    ids=["context-default", "context-on", "context-kill-switch", "context-adp", "generation"],
)
def test_only_a_context_server_without_attention_dp_works_early(
    monkeypatch, role, attention_dp, env_val, enabled
):
    """Under attention DP or TLLM_EARLY_HOST_WORK=0 early host work is disabled."""
    if env_val is None:
        monkeypatch.delenv(EARLY_HOST_WORK_ENV, raising=False)
    else:
        monkeypatch.setenv(EARLY_HOST_WORK_ENV, env_val)
    llm_args = SimpleNamespace(env_overrides={_DISAGG_ROLE_ENV: role})
    assert _early_host_work_enabled(object(), llm_args, attention_dp) is enabled
    assert not _early_host_work_enabled(None, llm_args, attention_dp)


def test_a_context_server_enqueues_cancels_and_reaps_before_the_wait(monkeypatch):
    """Early host work enqueues into waiting_queue, cancels queued items, and reaps old sends
    without mutating active_requests or running admission/merge."""
    executor = _executor()
    executor.active_requests = [object()]
    monkeypatch.setattr(PyExecutor, "should_stop_processing", property(lambda self: False))

    assert executor._early_host_work_before_wait(forward_ok=True) is True

    executor._fetch_and_enqueue_requests.assert_called_once_with(
        executor.waiting_queue,
        total_num_live_requests=1,
        allow_batch_wait=False,
    )
    executor._cancel_queued_requests.assert_called_once_with(executor.waiting_queue)
    executor.disagg.reap_context_sends.assert_called_once_with(0)
    assert len(executor.active_requests) == 1


def test_early_host_work_skips_ingress_with_prefix_reservations_or_batch_wait(monkeypatch):
    """When connector prefix reservations or a positive batch_wait_timeout_ms window are active,
    early host work skips ingress (avoiding double termination / altering batch wait) but still
    reaps completed context sends."""
    monkeypatch.setattr(PyExecutor, "should_stop_processing", property(lambda self: False))
    for kwargs in ({"prefix_reservations": True}, {"batch_wait_timeout_ms": 25}):
        executor = _executor(**kwargs)
        assert executor._early_host_work_before_wait(forward_ok=True) is True
        executor._fetch_and_enqueue_requests.assert_not_called()
        executor._cancel_queued_requests.assert_not_called()
        executor.disagg.reap_context_sends.assert_called_once_with(0)


def test_early_host_work_votes_and_aligns_peer_failure_and_fatal(monkeypatch):
    """In multi-rank mode:
    - a rank whose local should_stop_processing flipped True still participates in the vote;
    - on a recoverable peer failure, healthy ranks synchronize sample_state.sampler_event before
      _handle_errors releases sampler state / sequence slots; on a fatal peer failure, the event
      wait is skipped so a wedged device cannot block teardown;
    - an immediate_fatal error during sampler_event.synchronize escalates _fatal_error before
      teardown and raises after cleanup on multi-rank jobs so peers do not hang in the next
      collective."""
    for peer_fatal in (False, True):
        executor = _executor()
        executor.dist = SimpleNamespace(rank=0, world_size=2, tp_size=2, cp_size=1)
        executor._fatal_error = None
        monkeypatch.setattr(PyExecutor, "should_stop_processing", property(lambda self: False))
        order = []
        handled = []
        sample_state = SimpleNamespace(
            sampler_event=SimpleNamespace(synchronize=lambda: order.append("sampler_sync"))
        )

        def _handle(msg, *, charge_budget=True):
            order.append("handle_errors")
            handled.append((msg, charge_budget, executor._fatal_error is not None))
            if executor._fatal_error is not None:
                executor.is_shutdown = True
            executor.active_requests.clear()

        executor.active_requests = [object()]
        executor._handle_errors = _handle
        votes = []

        def _vote(payload):
            votes.append(payload)
            return [payload, (False, peer_fatal, False)]

        executor._allgather_model_parallel_status = _vote
        assert (
            executor._early_host_work_before_wait(forward_ok=True, sample_state=sample_state)
            is False
        )
        assert votes == [(True, False, True)]
        assert order == (["handle_errors"] if peer_fatal else ["sampler_sync", "handle_errors"])
        assert len(handled) == 1 and handled[0][1] is False
        assert handled[0][2] is peer_fatal
        assert (executor._fatal_error is not None) is peer_fatal
        assert executor.is_shutdown is peer_fatal
        assert executor.active_requests == []
        executor._fetch_and_enqueue_requests.assert_not_called()
        executor.disagg.reap_context_sends.assert_not_called()

    # An immediate_fatal error raised by sampler_event.synchronize after the peer vote escalates
    # _fatal_error, runs cleanup, and raises on multi-rank jobs so the rank-crash watchdog fires
    # instead of leaving peers blocked in the next collective.
    ex_sync_fatal = _executor()
    ex_sync_fatal.dist = SimpleNamespace(rank=0, world_size=2, tp_size=2, cp_size=1)
    ex_sync_fatal._fatal_error = None
    monkeypatch.setattr(PyExecutor, "should_stop_processing", property(lambda self: False))
    sync_fatal_handled = []
    ex_sync_fatal._handle_errors = lambda msg, *, charge_budget=True: sync_fatal_handled.append(
        (msg, charge_budget, ex_sync_fatal._fatal_error is not None)
    )
    ex_sync_fatal._allgather_model_parallel_status = lambda payload: [
        payload,
        (False, False, False),
    ]
    bad_sample = SimpleNamespace(
        sampler_event=SimpleNamespace(
            synchronize=lambda: (_ for _ in ()).throw(
                RuntimeError("CUDA error: an illegal memory access was encountered")
            )
        )
    )
    with pytest.raises(RuntimeError, match="Fatal error waiting for sampler event") as exc_info:
        ex_sync_fatal._early_host_work_before_wait(forward_ok=True, sample_state=bad_sample)
    assert ex_sync_fatal._fatal_error is exc_info.value
    assert len(sync_fatal_handled) == 1
    assert sync_fatal_handled[0][1] is False and sync_fatal_handled[0][2] is True

    # Any sync error from sampler_event.synchronize() — even one not classified as
    # immediate_fatal — must also fail-stop because completion of the launched sample
    # and its side-stream D2H copy cannot be confirmed before tearing down resources.
    ex_sync_rec = _executor()
    ex_sync_rec.dist = SimpleNamespace(rank=0, world_size=2, tp_size=2, cp_size=1)
    ex_sync_rec._fatal_error = None
    monkeypatch.setattr(PyExecutor, "should_stop_processing", property(lambda self: False))
    sync_rec_handled = []
    ex_sync_rec._handle_errors = lambda msg, *, charge_budget=True: sync_rec_handled.append(
        (msg, charge_budget, ex_sync_rec._fatal_error is not None)
    )
    ex_sync_rec._allgather_model_parallel_status = lambda payload: [
        payload,
        (False, False, False),
    ]
    rec_sample = SimpleNamespace(
        sampler_event=SimpleNamespace(
            synchronize=lambda: (_ for _ in ()).throw(RuntimeError("transient sync hiccup"))
        )
    )
    with pytest.raises(RuntimeError, match="Fatal error waiting for sampler event") as rec_exc:
        ex_sync_rec._early_host_work_before_wait(forward_ok=True, sample_state=rec_sample)
    assert ex_sync_rec._fatal_error is rec_exc.value
    assert len(sync_rec_handled) == 1
    assert sync_rec_handled[0][1] is False and sync_rec_handled[0][2] is True

    # Shutdown / control pending on one rank votes (True, False, False): skips early work without failing batch.
    executor2 = _executor()
    executor2.dist = SimpleNamespace(rank=0, world_size=2, tp_size=2, cp_size=1)
    executor2._fatal_error = None
    executor2.is_shutdown = True
    monkeypatch.setattr(PyExecutor, "should_stop_processing", property(lambda self: True))
    executor2._allgather_model_parallel_status = lambda payload: [payload, (True, False, True)]
    assert executor2._early_host_work_before_wait(forward_ok=True) is True
    executor2._fetch_and_enqueue_requests.assert_not_called()
    executor2.disagg.reap_context_sends.assert_not_called()


def test_detached_transfer_retains_cancellation_when_active_sibling_shares_logical_id():
    """Cancelling a logical request ID with both an active sibling and a detached retained
    context transfer must keep the logical ID in canceled_req_ids for the detached transfer."""
    sibling = SimpleNamespace(
        py_request_id=770,
        is_child=True,
        parent_request_id=77,
        is_attention_dp_dummy=False,
        state=LlmRequestState.GENERATION_IN_PROGRESS,
        py_kv_transfer_timed_out=False,
        py_kv_transfer_committed_cause=None,
        py_decoding_iter=1,
        finish_by_reason=MagicMock(),
        is_finished=False,
    )
    detached_transfer = SimpleNamespace(
        py_request_id=771,
        is_child=True,
        parent_request_id=77,
        is_attention_dp_dummy=False,
    )
    ex = _executor()
    ex.active_requests = [sibling]
    ex.canceled_req_ids = [77]
    ex.kv_connector_manager = None
    ex._try_cancel_request = lambda req: True
    ex.async_transfer_manager = SimpleNamespace(
        requests_in_transfer=lambda: {detached_transfer.py_request_id: detached_transfer}
    )
    PyExecutor._handle_canceled_requests(ex)
    sibling.finish_by_reason.assert_called_once_with(FinishReason.CANCELLED)
    assert ex.canceled_req_ids == [77]


def test_early_intake_defers_shutdown_and_control_signals_and_fatal_drains_accumulated():
    """During early intake (defer_lifecycle_signals=True):
    1) SHUTDOWN / CONTROL items are parked in request_accumulated on rank 0 without flipping
       is_shutdown or control_requests mid-step, so in-flight requests publish first;
    2) Fatal teardown in _handle_errors drains parked request_accumulated items so accepted
       trailing requests still receive their terminal error response."""
    from tensorrt_llm._torch.pyexecutor.executor_request_queue import (
        CONTROL_REQUEST_ID,
        SHUTDOWN_REQUEST_ID,
        RequestQueueItem,
    )

    ex = object.__new__(PyExecutor)
    ex.dist = SimpleNamespace(rank=0, world_size=1)
    ex.is_shutdown = False
    ex.control_requests = []
    ex.canceled_req_ids = []
    ex.request_accumulated = []

    req_a = RequestQueueItem(1, request=SimpleNamespace(client_id=101))
    req_b = RequestQueueItem(2, request=SimpleNamespace(client_id=102))
    shutdown_item = RequestQueueItem(SHUTDOWN_REQUEST_ID)
    accepted = PyExecutor._handle_special_queue_items(
        ex, [req_a, shutdown_item], defer_lifecycle_signals=True
    )
    assert accepted == [req_a]
    assert ex.is_shutdown is False
    assert ex.request_accumulated == [shutdown_item]

    ex.request_accumulated.clear()
    ctrl_item = RequestQueueItem(CONTROL_REQUEST_ID, control_requires_drain=False)
    accepted2 = PyExecutor._handle_special_queue_items(
        ex, [ctrl_item, req_b], defer_lifecycle_signals=True
    )
    assert accepted2 == []
    assert ex.control_requests == []
    assert ex.request_accumulated == [ctrl_item, req_b]

    # Fatal teardown drains parked req_b from request_accumulated and emits its error response.
    ex._fatal_error = RuntimeError("budget exhausted")
    ex.enable_attention_dp = False
    ex.gather_all_responses = False
    ex.enable_iter_perf_stats = False
    ex.kv_cache_transceiver = None
    ex._disagg_coordinator = MagicMock()
    ex.waiting_queue = _WaitingQueue()
    ex.executor_request_queue = SimpleNamespace(
        get_request_queue=queue.Queue, enqueue_shutdown_request=lambda: None
    )
    ex._pending_transfer_responses = []
    ex._pending_response_terminations = []
    ex.active_requests = []
    emitted = []
    ex._enqueue_responses = lambda resps: emitted.extend(resps)
    ex._terminate_request = lambda req: None
    PyExecutor._handle_errors(ex, "fatal budget error", charge_budget=False)
    assert ex.request_accumulated == []
    assert [rid for rid, _ in emitted] == [2]


def test_early_host_work_graceful_shutdown_peer_fatal_drains_and_immediate_fatal_failstops(
    monkeypatch,
):
    """1) Even when already in graceful shutdown (is_shutdown=True), a rank that hit a non-fatal
       local error still enters fatal drain when a peer votes fatal (local_was_fatal=False).
    2) An immediate_fatal local error fails-stop without entering the CUDA-staged allgather."""
    monkeypatch.setattr(PyExecutor, "should_stop_processing", property(lambda self: False))
    ex = _executor()
    ex.dist = SimpleNamespace(rank=0, world_size=2, tp_size=2, cp_size=1)
    ex.is_shutdown = True
    ex._fatal_error = None
    handled = []
    ex._handle_errors = lambda msg, *, charge_budget=True: handled.append(
        (msg, charge_budget, ex._fatal_error is not None)
    )
    ex._allgather_model_parallel_status = lambda payload: [payload, (False, True, False)]
    assert ex._early_host_work_before_wait(forward_ok=False) is False
    assert ex._fatal_error is not None
    assert len(handled) == 1 and handled[0][1] is False and handled[0][2] is True

    # Immediate fatal error raises before calling allgather.
    ex2 = _executor()
    ex2.dist = SimpleNamespace(rank=1, world_size=2, tp_size=2, cp_size=1)
    ex2._fatal_error = RuntimeError("CUDA error: an illegal memory access was encountered")
    ex2._allgather_model_parallel_status = MagicMock(
        side_effect=AssertionError("must not enter collective after immediate_fatal")
    )
    with pytest.raises(RuntimeError, match="illegal memory access"):
        ex2._vote_early_host_work(forward_ok=False)
    ex2._allgather_model_parallel_status.assert_not_called()


def test_non_overlap_harvest_vote_aligns_peers_and_failstops_on_immediate_fatal():
    """1) Under multi-rank early host work, a rank-local sampler harvest failure in
       _update_requests votes before teardown so healthy peers also fail/clear the batch
       (preventing divergent active_requests, KV send initiation, and next-iter prefer_cpu).
    2) An immediate_fatal harvest error (e.g. illegal memory access at sampler_event.synchronize)
       raises fail-stop without re-entering any collective or compensating reap."""
    from tensorrt_llm._torch.pyexecutor.error_classification import ErrorBudget

    # Peer harvest failure propagates non-budget teardown to healthy rank 0.
    ex = _executor()
    ex.dist = SimpleNamespace(rank=0, world_size=2, tp_size=2, cp_size=1)
    ex.resource_manager = object()
    ex._fatal_error = None
    ex._error_budget = ErrorBudget(budget=1.0)
    ex.active_requests = [object()]
    ex.sampler = SimpleNamespace(update_requests=lambda *a, **k: None)
    ex._accumulate_spec_dec_stats = lambda *a, **k: None
    local_votes = []

    def _vote_harvest(payload):
        local_votes.append(payload)
        return [payload, (False, False)]

    ex._allgather_model_parallel_status = _vote_harvest
    handled = []

    def _handle(msg, *, charge_budget=True):
        handled.append((msg, charge_budget))
        ex.active_requests.clear()

    ex._handle_errors = _handle
    sample_state = SimpleNamespace(nonfinite_requests=[], requests=[])
    assert PyExecutor._finish_non_overlap_sample_update(ex, sample_state) is False
    assert local_votes == [(True, False)]
    assert ex._error_budget.budget == 1.0
    assert len(handled) == 1 and handled[0][1] is False
    assert ex.active_requests == []

    # Immediate fatal error during harvest raises fail-stop before any allgather.
    ex_imm = _executor()
    ex_imm.dist = SimpleNamespace(rank=1, world_size=2, tp_size=2, cp_size=1)
    ex_imm.resource_manager = object()
    ex_imm._fatal_error = None
    ex_imm._error_budget = ErrorBudget(budget=1.0)
    ex_imm.sampler = SimpleNamespace(
        update_requests=lambda *a, **k: (_ for _ in ()).throw(
            RuntimeError("CUDA error: an illegal memory access was encountered")
        )
    )
    ex_imm._handle_errors = lambda msg, *, charge_budget=True: setattr(
        ex_imm, "_fatal_error", RuntimeError(msg)
    )
    ex_imm._allgather_model_parallel_status = MagicMock(
        side_effect=AssertionError("must not enter collective after immediate_fatal harvest")
    )
    with pytest.raises(RuntimeError, match="illegal memory access"):
        PyExecutor._finish_non_overlap_sample_update(ex_imm, object())
    ex_imm._allgather_model_parallel_status.assert_not_called()

    # A sampler_event.synchronize() failure with a recoverable message must still fail-stop
    # before voting in _allgather_mp_flags so in-flight sampler slots are never reused.
    ex_wait = _executor()
    ex_wait.dist = SimpleNamespace(rank=0, world_size=2, tp_size=2, cp_size=1)
    ex_wait.resource_manager = object()
    ex_wait._fatal_error = None
    ex_wait._error_budget = ErrorBudget(budget=1.0)
    ex_wait.sampler = SimpleNamespace(update_requests=MagicMock())
    wait_handled = []
    ex_wait._handle_errors = lambda msg, *, charge_budget=True: wait_handled.append(
        (msg, charge_budget, ex_wait._fatal_error)
    )
    ex_wait._allgather_model_parallel_status = MagicMock(
        side_effect=AssertionError("must not vote after sampler wait failure")
    )
    bad_wait_state = SimpleNamespace(
        sampler_event=SimpleNamespace(
            synchronize=lambda: (_ for _ in ()).throw(RuntimeError("transient sync hiccup"))
        ),
        nonfinite_requests=[],
        requests=[],
    )
    with pytest.raises(SamplerWaitError, match="transient sync hiccup") as wait_exc:
        PyExecutor._finish_non_overlap_sample_update(ex_wait, bad_wait_state)
    assert ex_wait._fatal_error is wait_exc.value
    assert len(wait_handled) == 1
    assert wait_handled[0][1] is False
    assert wait_handled[0][2] is wait_exc.value
    ex_wait._allgather_model_parallel_status.assert_not_called()
    ex_wait.sampler.update_requests.assert_not_called()


def test_allow_batch_wait_false_disables_idle_prefer_cpu_and_clock_side_effects():
    """``_fetch_and_enqueue_requests(..., allow_batch_wait=False)`` forces idle=False so it:
    - passes zero timeout and wait_for_batch=False;
    - never flips prefer_cpu=True via idle (preventing cross-transport deadlock);
    - never emits mid-iteration quiescent_stats, response flushes, or duplicate clock/timer updates."""
    executor = object.__new__(PyExecutor)
    executor.enable_attention_dp = False
    executor.enable_iter_perf_stats = True
    executor.kv_connector_manager = None
    executor.control_requests = []
    executor.canceled_req_ids = []
    executor.active_requests = []
    executor.kv_cache_transceiver = None
    executor.is_shutdown = False
    executor._benchmark_sweep = False
    executor.is_benchmark_disagg = False
    executor.is_warmup = False
    executor._disable_mpi = False
    executor.request_accumulated = []
    executor._fetch_may_block = False
    executor.dist = SimpleNamespace(rank=0, world_size=2, tp_size=2, cp_size=1)
    executor._disagg_coordinator = SimpleNamespace(
        has_retiring_gen_receives=False, requires_gen_cancellation_consensus=False
    )
    executor._has_pending_context_retirement = lambda: False
    executor._has_pending_connector_transfers = lambda: False
    executor._has_pending_iteration_stats_work = lambda: False
    executor._flush_staged_responses = MagicMock()
    executor._publish_rank_observations = MagicMock()
    executor._pending_rank_observations = []
    executor._maybe_emit_quiescent_stats = MagicMock()
    executor._first_token_timer = MagicMock()
    pause_cm = MagicMock()
    pause_cm.__enter__ = MagicMock(return_value=None)
    pause_cm.__exit__ = MagicMock(return_value=False)
    executor.hang_detector = SimpleNamespace(pause=lambda: pause_cm)
    from tensorrt_llm._torch.pyexecutor.executor_request_queue import (
        CONTROL_REQUEST_ID,
        RequestQueueItem,
    )

    ctrl_item = RequestQueueItem(CONTROL_REQUEST_ID, control_requires_drain=False)
    normal_item = RequestQueueItem(42, request=SimpleNamespace(client_id=142))
    recorded = {}

    def _get(timeout, **kwargs):
        recorded["timeout"] = timeout
        recorded["kwargs"] = kwargs
        return [ctrl_item, normal_item]

    def _bcast(reqs, **kwargs):
        recorded["bcast_kwargs"] = kwargs
        return reqs

    executor.executor_request_queue = SimpleNamespace(get_from_request_queue=_get)
    executor.request_broadcaster = SimpleNamespace(broadcast=_bcast, rank0_now=12.0, rank0_aux=1.0)
    executor._waiting_queue_needs_clock = True

    class _ClockedQueue(_WaitingQueue):
        def __init__(self):
            super().__init__()
            self.set_now = MagicMock()

    waiting = _ClockedQueue()
    executor._fetch_and_enqueue_requests(waiting, 0, allow_batch_wait=False)
    assert recorded["timeout"] == datetime.timedelta(0)
    assert recorded["kwargs"]["wait_for_batch"] is False
    assert recorded["bcast_kwargs"]["prefer_cpu"] is False
    assert executor.control_requests == []
    assert executor.request_accumulated == [ctrl_item, normal_item]
    assert list(waiting) == []
    executor._flush_staged_responses.assert_not_called()
    executor._publish_rank_observations.assert_not_called()
    executor._first_token_timer.observe.assert_not_called()
    executor._maybe_emit_quiescent_stats.assert_not_called()
    waiting.set_now.assert_not_called()


def test_handle_canceled_requests_preserves_retained_context_transfer_aborts():
    """Late aborts resolved during early enqueue for requests already outside active_requests but
    still retained in async_transfer_manager must survive _handle_canceled_requests (deduplicated
    across sibling child transfers) so the next iteration's _progress_context_cancellations cancels
    their send."""
    executor = object.__new__(PyExecutor)
    executor.canceled_req_ids = [77]
    executor.active_requests = []
    executor.waiting_queue = _WaitingQueue()
    executor.kv_cache_transceiver = object()
    executor._disagg_coordinator = SimpleNamespace(
        requires_gen_cancellation_consensus=False,
        supports_logical_context_cancellation=lambda _req: True,
    )
    executor.async_transfer_manager = SimpleNamespace(
        requests_in_transfer=lambda: {
            101: SimpleNamespace(py_request_id=101, is_child=True, parent_request_id=77),
            102: SimpleNamespace(py_request_id=102, is_child=True, parent_request_id=77),
        }
    )
    executor.kv_connector_manager = None
    PyExecutor._handle_canceled_requests(executor)
    assert executor.canceled_req_ids == [77]


def test_non_overlap_loop_clears_sample_state_when_peer_forward_fails(monkeypatch):
    """When _early_host_work is active and a peer fails forward/sampling while this rank succeeded,
    _executor_loop clears sample_state so _process_iter_stats is skipped, borrowed timing events
    are released, and _process_close_out_iter_stats runs like on the failing peer."""
    import tensorrt_llm._torch.pyexecutor.py_executor as pe_mod
    from tensorrt_llm._torch.disaggregation.orchestration.coordinator import NoopDisaggCoordinator
    from tensorrt_llm._torch.pyexecutor.scheduler.scheduler import ScheduledRequests

    for target in ("torch.cuda.set_device", "cudart.cudaSetDevice", "CUASSERT"):
        monkeypatch.setattr(f"{pe_mod.__name__}.{target}", MagicMock())

    executor = object.__new__(PyExecutor)
    executor._disagg_coordinator = NoopDisaggCoordinator()
    executor.device_id = 0
    profiler = MagicMock()
    profiler.__enter__.return_value = MagicMock()
    executor._profiler = MagicMock(return_value=profiler)
    executor.hang_detector = MagicMock()
    executor.enable_iter_perf_stats = True
    executor.enable_kv_cache_events = False
    executor.enable_attention_dp = False
    executor.enable_kv_pool_rebalance = False
    executor.is_benchmark_disagg = False
    executor.iter_counter = 0
    executor._resource_governor_enabled = False
    executor._is_kv_manager_v2 = False
    executor._mm_encoder_item_scheduling_enabled = False
    executor._is_warmup = False
    executor.is_shutdown = False
    executor._fatal_error = None
    executor.kv_cache_transceiver = object()
    executor.kv_connector_manager = None
    executor.guided_decoder = None
    executor.capturable_guided_decoder = None
    executor.drafter = None
    executor.speculation_gate = None
    executor.dwdp_manager = None
    executor.dense_dwdp_manager = None
    executor.active_requests = [object()]
    executor.waiting_queue = _WaitingQueue()
    executor.control_requests = []
    executor._pending_num_new_active_requests = 0
    executor._early_host_work = True
    executor.dist = SimpleNamespace(rank=0, world_size=2, tp_size=2, cp_size=1)
    executor.resource_manager = SimpleNamespace(prepare_resources=MagicMock(), resource_managers={})
    executor.model_engine = MagicMock()
    ev_start, ev_end = object(), object()
    released = []
    executor.perf_manager = SimpleNamespace(
        enabled=False,
        create_timing_events=lambda: (None, None, None),
        borrow_forward_timing_events=lambda: (ev_start, ev_end),
        record_perf_events=lambda *a: MagicMock(
            __enter__=lambda s: MagicMock(), __exit__=lambda *a: None
        ),
        release_forward_timing_events=lambda s, e: released.append((s, e)),
    )

    batch = ScheduledRequests()
    batch.append_context_request(
        SimpleNamespace(is_last_context_chunk=True, is_attention_dp_dummy=False)
    )
    passes = iter([(batch, SimpleNamespace(num_new_active_requests=0)), (None, None)])
    executor._prepare_and_schedule_batch = lambda: next(passes)
    executor._check_benchmark_disagg_gate = MagicMock(return_value=(True, False))
    executor._can_queue = MagicMock(return_value=(True, True))
    executor._step_scope = MagicMock()
    executor._forward_step = MagicMock(return_value={"logits": None})
    executor._sample_async = MagicMock(return_value=object())
    executor._allgather_model_parallel_status = lambda payload: [payload, (False, False, False)]
    executor._handle_errors = MagicMock(
        side_effect=lambda *a, **k: executor.active_requests.clear()
    )
    executor._process_iter_stats = MagicMock(
        side_effect=AssertionError("must not run on peer failure")
    )
    close_out = []
    executor._process_close_out_iter_stats = lambda *a: close_out.append(True)
    for name in (
        "_terminate_requests",
        "_pause_requests",
        "_release_unused_connector_reservations",
        "_prepare_disagg_gen_transmission_complete",
        "_handle_first_token_response",
        "_handle_dynamic_draft_len",
        "_maybe_record_hang_diagnostic_phase",
        "_finalize_adp_dummy_allocation",
        "_collect_scheduled_batch_stats",
        "_commit_kv_cache_stats",
        "_maybe_prefetch_next_iter_mm_encoders",
        "_handle_guided_decoder_errors",
        "_enqueue_responses",
        "_kv_connector_terminate_requests",
        "_flush_pending_transfer_responses",
        "_flush_iter_stats_synced",
    ):
        setattr(executor, name, MagicMock())

    PyExecutor._executor_loop(executor)

    executor._process_iter_stats.assert_not_called()
    assert released == [(ev_start, ev_end)]
    assert close_out == [True]


def test_disagg_role_precedence(monkeypatch):
    """disagg_role reads llm_args.env_overrides before os.environ and normalizes role."""
    monkeypatch.delenv(_DISAGG_ROLE_ENV, raising=False)
    assert disagg_role(None) == "generation"

    monkeypatch.setenv(_DISAGG_ROLE_ENV, "ctx0")
    assert disagg_role(None) == "context"

    # env_overrides takes precedence over process env.
    assert (
        disagg_role(SimpleNamespace(env_overrides={_DISAGG_ROLE_ENV: "generation"})) == "generation"
    )

    monkeypatch.setenv(_DISAGG_ROLE_ENV, "generation")
    assert disagg_role(SimpleNamespace(env_overrides={_DISAGG_ROLE_ENV: "ctx_worker"})) == "context"
    from tensorrt_llm._torch.pyexecutor._util import _disagg_role

    assert (
        _disagg_role(SimpleNamespace(env_overrides={_DISAGG_ROLE_ENV: "ctx_worker"})) == "context"
    )
    assert _disagg_role(SimpleNamespace(env_overrides={_DISAGG_ROLE_ENV: "gen0"})) == "generation"


def test_detached_transfer_retention_respects_connector_and_cancellable_guards():
    """Retained transfer cancellation IDs are preserved only when no KV connector is attached
    and the transfer supports logical context cancellation."""
    detached = SimpleNamespace(
        py_request_id=881,
        is_child=False,
        parent_request_id=881,
        is_attention_dp_dummy=False,
    )
    for connector, supports_cancel, expected in (
        (None, True, [881]),
        (None, False, []),
        (object(), True, []),
    ):
        ex = _executor()
        ex.active_requests = []
        ex.canceled_req_ids = [881]
        ex.kv_connector_manager = connector
        ex._disagg_coordinator.supports_logical_context_cancellation.return_value = supports_cancel
        ex.async_transfer_manager = SimpleNamespace(
            requests_in_transfer=lambda: {detached.py_request_id: detached}
        )
        PyExecutor._handle_canceled_requests(ex)
        assert ex.canceled_req_ids == expected


def test_non_overlap_applies_pending_pipelined_context_failure_before_responses(monkeypatch):
    """When early reap_context_sends(0) retires a failed earlier slice of a pipelined transfer
    during the request's last chunk, _executor_loop applies the pending failure before
    _handle_responses so a max_tokens=1 context request receives an error instead of finishing
    normally."""
    from contextlib import nullcontext

    import torch

    import tensorrt_llm._torch.pyexecutor.py_executor as pe_mod
    from tensorrt_llm._torch.disaggregation.orchestration.coordinator import (
        DisaggTransferCoordinator,
    )
    from tensorrt_llm._torch.pyexecutor.scheduler.scheduler import ScheduledRequests

    for target in ("torch.cuda.set_device", "cudart.cudaSetDevice", "CUASSERT"):
        monkeypatch.setattr(f"{pe_mod.__name__}.{target}", MagicMock())
    monkeypatch.setattr(torch.cuda, "stream", lambda stream=None: nullcontext())

    req = SimpleNamespace(
        request_id=501,
        py_request_id=501,
        py_disagg_request_id=501,
        py_disaggregated_params=None,
        is_child=False,
        parent_request_id=501,
        is_attention_dp_dummy=False,
        is_last_context_chunk=True,
        is_context_only_request=True,
        is_generation_only_request=False,
        is_context_finished=True,
        is_finished_due_to_length=False,
        is_finished_due_to_cancellation=False,
        is_finished=True,
        state=LlmRequestState.GENERATION_COMPLETE,
        py_kv_transfer_committed_cause=None,
    )
    failed_requests = []
    published_normal = []

    class _FakeTransceiver:
        pipeline_transfer_enabled = True
        kv_transfer_timeout_ms = None

        def __init__(self):
            self._retired = set()
            self._reaped = False

        def has_retired_send_session(self, r):
            return r.py_request_id in self._retired

        def check_context_transfer_status(self, at_least_request_num=0):
            if not self._reaped:
                self._reaped = True
                self._retired.add(req.py_request_id)
                return SimpleNamespace(
                    error_request_ids=[req.py_request_id], completed_request_ids=[]
                )
            return SimpleNamespace(error_request_ids=[], completed_request_ids=[])

        def respond_and_send_async(self, r):
            raise AssertionError("retired pipelined send must not be re-sent")

    class _FakeTransferMgr:
        should_store_blocks = False

        def requests_in_transfer(self):
            return {}

        def start_transfer(self, r):
            raise AssertionError("retired pipelined send must not start_transfer")

    transceiver = _FakeTransceiver()
    transfer_mgr = _FakeTransferMgr()
    executor = object.__new__(PyExecutor)
    executor.device_id = 0
    executor.execution_stream = None
    profiler = MagicMock()
    profiler.__enter__.return_value = MagicMock()
    executor._profiler = MagicMock(return_value=profiler)
    executor.hang_detector = MagicMock()
    executor.enable_iter_perf_stats = False
    executor.enable_kv_cache_events = False
    executor.enable_attention_dp = False
    executor.enable_kv_pool_rebalance = False
    executor.enable_early_first_token_response = False
    executor.is_benchmark_disagg = False
    executor._packed_sync_enabled = False
    executor.iter_counter = 0
    executor._resource_governor_enabled = False
    executor._is_kv_manager_v2 = False
    executor._mm_encoder_item_scheduling_enabled = False
    executor._is_warmup = False
    executor.is_shutdown = False
    executor._fatal_error = None
    executor.executor_request_queue = SimpleNamespace(batch_wait_timeout_ms=0)
    executor.kv_cache_transceiver = transceiver
    executor.kv_connector_manager = None
    executor.guided_decoder = None
    executor.capturable_guided_decoder = None
    executor.drafter = None
    executor.speculation_gate = None
    executor.dwdp_manager = None
    executor.dense_dwdp_manager = None
    executor.active_requests = [req]
    executor.waiting_queue = _WaitingQueue()
    executor.control_requests = []
    executor.canceled_req_ids = []
    executor._pending_num_new_active_requests = 0
    executor._early_host_work = True
    executor.dist = SimpleNamespace(rank=0, world_size=1, tp_size=1, cp_size=1)
    executor.resource_manager = SimpleNamespace(
        prepare_resources=MagicMock(), update_resources=MagicMock(), resource_managers={}
    )
    executor.model_engine = SimpleNamespace(attn_metadata=None, kv_cache_dtype_byte_size=None)
    executor.perf_manager = SimpleNamespace(
        enabled=False,
        create_timing_events=lambda: (None, None, None),
        record_perf_events=lambda *a: MagicMock(
            __enter__=lambda s: MagicMock(), __exit__=lambda *a: None
        ),
        compute_batch_gpu_times=lambda *a: None,
    )

    def _fail_requests(msg, requests, *, charge_budget=True):
        failed_requests.extend((msg, r.py_request_id, r.state, charge_budget) for r in requests)
        for r in requests:
            if r in executor.active_requests:
                executor.active_requests.remove(r)

    effects = SimpleNamespace(
        fail_requests=_fail_requests,
        fail_fatal=MagicMock(),
        enqueue_responses=MagicMock(),
        enqueue_transfer_responses=MagicMock(),
        terminate_requests=MagicMock(),
    )
    registry = SimpleNamespace(
        active_requests=lambda: executor.active_requests,
        contains=lambda r: r in executor.active_requests,
        remove=lambda r: executor.active_requests.remove(r),
        canceled_request_ids=lambda: executor.canceled_req_ids,
    )
    coordinator = DisaggTransferCoordinator(
        transceiver=executor.kv_cache_transceiver,
        transfer_manager=transfer_mgr,
        kv_cache_manager=None,
        dist=executor.dist,
        effects=effects,
        registry=registry,
        enable_attention_dp=False,
    )
    coordinator.handle_timeouts_synced = MagicMock()
    coordinator.check_transfer_timeouts = MagicMock()
    executor._disagg_coordinator = coordinator

    batch = ScheduledRequests()
    batch.append_context_request(req)
    passes = iter([(batch, None), (None, None)])
    executor._prepare_and_schedule_batch = lambda: next(passes)
    executor._check_benchmark_disagg_gate = MagicMock(return_value=(True, False))
    executor._can_queue = MagicMock(return_value=(True, True))
    executor._step_scope = MagicMock()
    executor._forward_step = MagicMock(return_value={"logits": None})
    executor._sample_async = MagicMock(
        return_value=SimpleNamespace(nonfinite_requests=[], requests=[req])
    )
    executor._update_requests = lambda state, rm=None, *, defer_error_handling=False: True
    executor._fetch_and_enqueue_requests = MagicMock()
    executor._cancel_queued_requests = MagicMock()
    executor._handle_responses = (
        lambda: published_normal.extend(r.py_request_id for r in executor.active_requests) or []
    )
    for name in (
        "_terminate_requests",
        "_pause_requests",
        "_release_unused_connector_reservations",
        "_prepare_disagg_gen_transmission_complete",
        "_handle_first_token_response",
        "_handle_dynamic_draft_len",
        "_maybe_record_hang_diagnostic_phase",
        "_finalize_adp_dummy_allocation",
        "_collect_scheduled_batch_stats",
        "_commit_kv_cache_stats",
        "_maybe_prefetch_next_iter_mm_encoders",
        "_handle_guided_decoder_errors",
        "_update_request_states",
        "_handle_nonfinite_logits",
        "_handle_capturable_guided_decoder_errors",
        "_merge_pending_transfer_responses",
        "_handle_canceled_requests",
        "_enqueue_responses",
        "_kv_connector_terminate_requests",
        "_flush_pending_transfer_responses",
        "_flush_iter_stats_synced",
        "_adp_clear_packed_sync_state",
        "_process_close_out_iter_stats",
    ):
        setattr(executor, name, MagicMock())
    monkeypatch.setattr(PyExecutor, "should_stop_processing", property(lambda _s: False))

    PyExecutor._executor_loop(executor)

    assert published_normal == []
    assert len(failed_requests) == 1
    assert failed_requests[0][1] == 501
    assert failed_requests[0][2] == LlmRequestState.DISAGG_TRANS_ERROR
    assert failed_requests[0][3] is False
