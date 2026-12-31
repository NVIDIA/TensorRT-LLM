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
"""TLLM_OVERLAP_CTX_FINISH_FIRST: on a disaggregated context server the overlap loop finishes the
previous batch (waits for it, starts its KV sends, returns its responses) before it launches the
next forward, instead of after that launch.

Each loop test drives one iteration that forwards a batch while a previous batch is pending,
then a shutdown pass, through the real ``_executor_loop_overlap`` body on one rank with the
executor's helpers recorded.
"""

import threading
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import torch
from _torch.disaggregation.fake_dist import FakeDistGroup

from tensorrt_llm._torch.pyexecutor.error_classification import ErrorBudget
from tensorrt_llm._torch.pyexecutor.executor_request_queue import (
    ExecutorRequestQueue,
    RequestQueueItem,
)
from tensorrt_llm._torch.pyexecutor.llm_request import SequenceGroupState
from tensorrt_llm._torch.pyexecutor.py_executor import BatchState, PyExecutor
from tensorrt_llm._torch.pyexecutor.request_utils import RequestBroadcaster
from tensorrt_llm._torch.pyexecutor.scheduler import FCFSWaitingQueue
from tensorrt_llm._torch.pyexecutor.scheduler.scheduler import ScheduledRequests
from tensorrt_llm.mapping import Mapping

_DISAGG_ROLE_ENV = "TRTLLM_DISAGG_ROLE"
pytestmark = pytest.mark.cpu_only


def _request(
    request_id: int,
    dummy: bool = False,
    *,
    is_child: bool = False,
    parent_request_id: int | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        py_request_id=request_id,
        is_context_only_request=True,
        is_finished=False,
        is_attention_dp_dummy=dummy,
        is_child=is_child,
        parent_request_id=parent_request_id if is_child else request_id,
        is_last_context_chunk=True,
        py_batch_idx=None,
    )


def _batch(*requests) -> ScheduledRequests:
    batch = ScheduledRequests()
    batch.reset_context_requests(list(requests))
    return batch


def _executor(
    monkeypatch,
    calls: list,
    *,
    finish_first: bool,
    previous,
    batch,
    attention_dp=False,
    world_size: int | None = None,
):
    """A bare executor whose first pass forwards ``batch`` with ``previous`` pending and whose second
    pass shuts down."""
    for target in ("torch.cuda.set_device", "cudart.cudaSetDevice", "CUASSERT"):
        monkeypatch.setattr(f"tensorrt_llm._torch.pyexecutor.py_executor.{target}", Mock())
    monkeypatch.setattr(torch.cuda, "stream", lambda stream=None: nullcontext())

    def record(name, result=None):
        def call(*args, **kwargs):
            calls.append(name)
            return result

        return call

    ws = world_size if world_size is not None else (2 if attention_dp else 1)
    executor = object.__new__(PyExecutor)
    executor._overlap_ctx_finish_first = finish_first
    executor.device_id = 0
    executor._is_warmup = False
    executor._fatal_error = None
    executor.execution_stream = None
    profiler = MagicMock()
    profiler.__enter__.return_value = Mock()
    executor._profiler = Mock(return_value=profiler)
    executor.hang_detector = MagicMock()
    executor.enable_iter_perf_stats = False
    executor.enable_kv_cache_events = False
    executor.enable_attention_dp = attention_dp
    executor.gather_all_responses = False
    executor._intake_window = threading.Event()
    executor.enable_early_first_token_response = False
    executor.is_benchmark_disagg = False
    executor.iter_counter = 0
    executor._resource_governor_enabled = False
    executor._is_kv_manager_v2 = True
    executor._mm_encoder_item_scheduling_enabled = False
    executor.kv_connector_manager = None
    executor.kv_cache_transceiver = Mock()
    executor.guided_decoder = None
    executor.capturable_guided_decoder = None
    executor.speculation_gate = None
    executor.drafter = None
    executor.sampler = Mock()
    executor.dist = SimpleNamespace(
        rank=0,
        tp_size=ws,
        cp_size=1,
        world_size=ws,
        has_pp=lambda: False,
        tp_allgather_int64=lambda vec, *, prefer_cpu=False, _ws=ws: [list(vec) for _ in range(_ws)],
    )
    executor.model_engine = SimpleNamespace(attn_metadata=None, kv_cache_dtype_byte_size=None)
    executor.previous_batch = previous
    executor.active_requests = [r for r in batch.all_requests()]
    executor.waiting_queue = []
    executor.request_accumulated = []
    executor.canceled_req_ids = []
    executor.is_shutdown = False
    executor._pending_transfer_responses = []
    executor._pending_response_terminations = []
    executor._merged_transfer_flush = None
    executor._postlaunch_build = False
    executor._postlaunch_genprep = False
    executor._postlaunch_items = []
    executor._postlaunch_gen_init = []

    passes = iter([(batch, None)])

    def prepare_and_schedule(*, defer_gen_receives):
        calls.append("schedule")
        return next(passes, (None, None))

    executor._prepare_and_schedule_batch = prepare_and_schedule
    executor._disagg_coordinator = MagicMock()
    executor._disagg_coordinator.handle_errors_synced.return_value = False
    executor._can_pause_for_rebalance = Mock(return_value=False)
    executor._check_benchmark_disagg_gate = Mock(return_value=(True, False))
    executor._can_queue = Mock(return_value=(True, True))
    executor._kv_connector_start_batch = Mock(return_value=(True, True))
    perf = MagicMock()
    perf.enabled = False
    perf.create_timing_events.return_value = (None, None, None)
    executor.perf_manager = perf
    executor.resource_manager = Mock()
    executor.resource_manager.update_resources = record("update_resources")
    executor._step_scope = MagicMock()
    executor._forward_step = record("forward", {"logits": None})
    executor._sample_async = record("sample", Mock())
    executor._update_requests = record("update_requests")
    executor._apply_sample_results = record("update_requests")
    executor._send_kv_async = record("send_kv")
    executor._flush_pending_transfer_responses = record("flush")
    executor._enqueue_responses = record("enqueue_responses")
    executor._handle_canceled_requests = record("handle_canceled")
    executor._update_request_states = record("update_request_states")
    executor._update_v2_context_resources = record("commit_context")
    executor._commit_kv_cache_stats = record("kv_stats")
    executor._update_v2_generation_resources = record("generation_resources")

    def handle_responses(
        *, emit_first_iter: bool, include_latest_logits: bool = False, protected=None
    ) -> list:
        calls.append("handle_responses")
        if include_latest_logits:
            calls.append("include_latest_logits")
        # Like the real pass: every non-excluded attention-DP dummy it sees is terminated.
        for request in list(executor.active_requests):
            if protected and id(request) in protected:
                continue
            if request.is_attention_dp_dummy:
                calls.append(("terminate_dummy", request.py_request_id))
                executor.active_requests.remove(request)
        executor._enqueue_responses([])
        return []

    executor._handle_responses = handle_responses
    for name in (
        "_release_unused_connector_reservations",
        "_terminate_recompute_paused_requests",
        "_pause_recompute_paused_requests",
        "_prepare_disagg_gen_transmission_complete",
        "_handle_dynamic_draft_len",
        "_maybe_record_hang_diagnostic_phase",
        "_finalize_adp_dummy_allocation",
        "_handle_first_token_response",
        "_maybe_prefetch_next_iter_mm_encoders",
        "_handle_guided_decoder_errors",
        "_handle_nonfinite_logits",
        "_wait_for_model_engine_input_copy",
        "_flush_iter_stats_synced",
        "_update_generation_requests_that_will_complete_next_iteration",
        "_take_pending_new_active_requests",
        "_kv_connector_terminate_requests",
    ):
        setattr(executor, name, Mock())
    return executor


def _pending(*requests) -> BatchState:
    return BatchState(
        scheduled_requests=_batch(*requests),
        sample_state=Mock(nonfinite_requests=[]),
    )


def _first_pass(calls: list) -> list:
    """The forwarding pass: everything before the shutdown pass's schedule."""
    return calls[: calls.index("schedule", calls.index("schedule") + 1)]


@pytest.mark.parametrize(
    "case",
    ["on", "off", "same", "parent", "encoder", "generation", "cancel", "multistep", "no_previous"],
)
def test_finish_order(monkeypatch, case):
    calls = []
    prev = _pending(_request(1))
    cur = _request(2)
    if case == "same":
        cur = _request(1)
    if case == "parent":
        cur = _request(2, is_child=True, parent_request_id=1)
    batch = _batch(cur)
    if case == "encoder":
        prev.scheduled_requests.encoder_requests = [_request(2)]
    if case == "generation":
        prev.scheduled_requests.generation_requests = [_request(3)]
    if case == "multistep":
        prev.multistep_prefix = (object(),)
        monkeypatch.setattr(
            "tensorrt_llm._torch.pyexecutor.py_executor.MultistepDecode.harvest", Mock()
        )
    if case == "no_previous":
        prev = None
    ex = _executor(monkeypatch, calls, finish_first=case != "off", previous=prev, batch=batch)
    ex.should_exclude_last_generation_logits = True
    if case == "cancel":
        ex.canceled_req_ids = [2]
    ex._executor_loop_overlap()
    step = _first_pass(calls)
    assert step.count("forward") == 1
    assert step.count("send_kv") == int(prev is not None)
    if prev is not None:
        assert step.count("update_requests") == 1 and step.count("handle_responses") == 1
        assert (step.index("handle_responses") < step.index("forward")) == (case == "on")
        assert ("include_latest_logits" in step) == (case == "on")
    assert ex.previous_batch.scheduled_requests is batch


@pytest.mark.parametrize("sibling_in_batch", [False, True])
def test_finish_first_guided_error_retires_only_unscheduled_sibling(
    monkeypatch: pytest.MonkeyPatch, sibling_in_batch: bool
) -> None:
    """A failed group must not start another prefill or release a sequence in flight."""
    parent = _request(1)
    sibling = _request(2, is_child=True, parent_request_id=1)
    other = _request(3)
    parent.py_client_id = 7
    parent.py_sequence_group = sibling.py_sequence_group = SequenceGroupState(size=2)
    sibling.is_disagg_context_transmission_state = False
    sibling.is_disagg_context_complete_state = False
    batch = _batch(parent, sibling) if sibling_in_batch else _batch(parent)
    ex = _executor(monkeypatch, [], finish_first=True, previous=_pending(_request(4)), batch=batch)
    ex.active_requests = [parent, sibling, other]
    ex.guided_decoder = Mock()
    ex.guided_decoder.execute.return_value = [(1, "bad grammar")]
    del ex._handle_guided_decoder_errors
    ex._transfer_owns_request_blocks = Mock(return_value=False)
    ex._terminate_request = Mock()
    ex._enqueue_responses = Mock()

    ex._executor_loop_overlap()

    assert ex.active_requests == ([sibling, other] if sibling_in_batch else [other])
    retired = [call.args[0] for call in ex._terminate_request.call_args_list]
    assert retired == ([parent] if sibling_in_batch else [parent, sibling])
    responses = [item for call in ex._enqueue_responses.call_args_list for item in call.args[0]]
    assert [(key, response.error_msg) for key, response in responses] == [(1, "bad grammar")]


@pytest.mark.parametrize("case", ["both", "mixed", "mixed_fatal", "success_mixed_fatal"])
def test_finish_first_forward_failure(monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    group = FakeDistGroup(world_size=2, tp_size=1, cp_size=2)
    calls = [[], []]
    workers = [
        _executor(monkeypatch, log, finish_first=True, previous=None, batch=_batch(_request(1)))
        for log in calls
    ]

    def run(rank: int) -> bool:
        ex = workers[rank]
        ex.dist = group.rank(rank)

        def forward(*args: object) -> dict | None:
            if case in ("mixed_fatal", "success_mixed_fatal") and rank == 1:
                ex._fatal_error = RuntimeError("fatal")
            if case == "success_mixed_fatal" or (case == "mixed" and rank == 1):
                return {"logits": None}
            return None

        ex._forward_step = Mock(side_effect=forward)
        ex._handle_errors = Mock()
        if case in ("both", "mixed_fatal"):
            ex._executor_loop_overlap()
            assert ex._event_loop_completed
            assert (ex._fatal_error is not None) == (case == "mixed_fatal")
        else:
            with pytest.raises(RuntimeError, match="step outcome"):
                ex._executor_loop_overlap()
        if case == "mixed_fatal" and rank == 0:
            ex._handle_errors.assert_called_once_with(str(ex._fatal_error), charge_budget=False)
        else:
            ex._handle_errors.assert_not_called()
        ex._forward_step.assert_called_once()
        return "sample" not in calls[rank] and ex.previous_batch is None

    assert group.run(run) == [True, True]


def test_finish_first_delivers_staged_responses_before_launch(monkeypatch):
    """Early first-token and staged transfer responses both flush before the next forward."""
    prev_req = _request(1)
    prev_req.py_batch_idx = 5
    prev_req.py_decoding_iter = 1
    prev_req.py_draft_tokens = []
    prev_req.is_cuda_graph_dummy = False
    prev_req.is_finished = False
    prev_req.py_kv_transfer_timed_out = False
    prev_req.is_generation_only_request = False
    prev_req.streaming = False
    prev_req.return_perf_metrics = False
    curr_req = _request(2)
    curr_req.py_batch_idx = 5
    curr_req.py_decoding_iter = 1
    curr_req.py_draft_tokens = []
    curr_req.is_cuda_graph_dummy = False
    curr_req.is_finished = False
    curr_req.py_kv_transfer_timed_out = False
    curr_req.is_generation_only_request = False
    curr_req.streaming = False
    curr_req.return_perf_metrics = False
    previous = _pending(prev_req)
    batch = _batch(curr_req)
    executor = _executor(
        monkeypatch,
        [],
        finish_first=True,
        previous=previous,
        batch=batch,
        attention_dp=False,
        world_size=1,
    )
    executor.active_requests.insert(0, prev_req)
    executor.client_io_during_gpu_wait = True
    executor.enable_early_first_token_response = True
    executor.should_exclude_last_generation_logits = False
    executor.force_terminate_ctx_for_partial_reuse = False
    executor.first_content_emit_iters = 1
    executor.stream_interval = 1
    executor.kv_cache_manager = SimpleNamespace(has_pending_preemption=lambda: False)
    executor._staged_responses = []
    executor._merged_transfer_flush = None
    executor.dist.rank = 0
    executor.dist.mapping = Mapping(world_size=1, tp_size=1)
    before = (10, "transfer before forward")
    after = (11, "transfer after forward")
    first_token = (prev_req.py_request_id, "first token")
    executor._pending_transfer_responses = [before]
    executor._pending_response_terminations = [10]
    del (
        executor._handle_responses,
        executor._flush_pending_transfer_responses,
        executor._enqueue_responses,
    )
    monkeypatch.setattr(
        "tensorrt_llm._torch.pyexecutor.py_executor.prepare_response",
        lambda *a, **kw: first_token[1],
    )
    events = []
    executor._terminate_request = lambda request_id: events.append(("terminate", request_id))
    executor._response_channel = SimpleNamespace(
        route=list, deliver=lambda responses: events.append(("deliver", responses))
    )

    def forward(*args):
        events.append(("forward", curr_req.py_batch_idx))
        executor._pending_transfer_responses.append(after)
        executor._pending_response_terminations.append(11)
        return {"logits": None}

    executor._forward_step = forward
    PyExecutor._executor_loop_overlap(executor)

    expected = [
        ("deliver", [first_token]),
        ("terminate", 10),
        ("deliver", [before]),
        ("forward", 5),
        ("terminate", 11),
    ]
    assert events[: len(expected)] == expected


@pytest.mark.parametrize("fatal", [False, True])
def test_finish_first_avoids_forward_after_sampling_failure(
    monkeypatch: pytest.MonkeyPatch, fatal: bool
) -> None:
    calls = []
    ex = _executor(
        monkeypatch,
        calls,
        finish_first=True,
        previous=_pending(_request(1)),
        batch=_batch(_request(2)),
    )
    ex._apply_sample_results = Mock(side_effect=RuntimeError("sample failed"))
    ex._error_budget = Mock()
    ex._error_budget.consume.return_value = fatal
    ex._handle_errors = Mock()
    ex._revert_unexecuted_alloc = Mock()
    ex._executor_loop_overlap()
    ex._handle_errors.assert_called_once()
    assert (ex._fatal_error is not None) == fatal
    ex._revert_unexecuted_alloc.assert_called_once()
    assert "forward" not in calls and "send_kv" not in calls
    assert ex.previous_batch is None


@pytest.mark.parametrize("cp, fatal", [(False, False), (True, False), (False, True)])
def test_finish_first_rejects_inconsistent_rank_state(cp: bool, fatal: bool) -> None:
    group = FakeDistGroup(world_size=2, tp_size=1 if cp else 2, cp_size=2 if cp else 1)

    def run(rank):
        ex = object.__new__(PyExecutor)
        ex.previous_batch = None if rank and not fatal else _pending(_request(1))
        ex.dist = group.rank(rank)
        ex._is_warmup = False
        ex._fatal_error = RuntimeError("fatal") if rank and fatal else None
        ex.canceled_req_ids = []
        with pytest.raises(RuntimeError, match="fatal state" if fatal else "batch ownership"):
            ex._can_finish_context_first(_batch(_request(2)), True)
        return True

    assert group.run(run) == [True, True]


@pytest.mark.parametrize(
    "error, fatal",
    [("sampling failed", False), ("CUDA error: an illegal memory access was encountered", True)],
)
def test_early_sample_error_with_peer_prevents_both_sends(error: str, fatal: bool) -> None:
    group = FakeDistGroup(world_size=2, tp_size=2)

    def run(rank: int) -> bool:
        ex = object.__new__(PyExecutor)
        ex.dist = group.rank(rank)
        ex._fatal_error = None
        ex._apply_sample_results = Mock(side_effect=RuntimeError(error) if rank else None)
        ex._error_budget = Mock(wraps=ErrorBudget())
        ex._handle_errors = Mock()
        ok = ex._apply_context_sample(_pending(_request(1)).sample_state)
        message = error if rank else "Sampling failed on another context rank"
        ex._handle_errors.assert_called_once_with(message, charge_budget=False)
        assert ex._error_budget.consume.call_count == rank
        assert (ex._fatal_error is not None) == fatal
        return ok

    assert group.run(run) == [False, False]


def test_context_sampler_wait_failure_stops_before_update() -> None:
    ex = object.__new__(PyExecutor)
    ex._apply_sample_results = Mock()
    ex._context_votes = Mock()
    state = Mock()
    state.sampler_event.synchronize.side_effect = RuntimeError("wait failed")
    with pytest.raises(RuntimeError, match="wait failed"):
        ex._apply_context_sample(state)
    ex._apply_sample_results.assert_not_called()
    ex._context_votes.assert_not_called()


def test_fatal_closes_admission_before_publishing(monkeypatch):
    ex = _executor(monkeypatch, [], finish_first=True, previous=None, batch=_batch())
    ex._fatal_error = RuntimeError("fatal")
    ex.executor_request_queue = ExecutorRequestQueue(ex.dist, 8, False, 0)
    ex._response_channel = None
    # A submission behind a control item has already left the raw queue.
    ex.request_accumulated = [RequestQueueItem(7, request=SimpleNamespace(client_id=None))]
    ex._enqueue_responses = Mock()
    attempts = []

    def publish(*args):
        attempts.append(ex.executor_request_queue.can_enqueue_request())
        with pytest.raises(AssertionError, match="shutdown"):
            ex.enqueue_request(SimpleNamespace())

    ex._publish_responses_and_terminate = publish
    ex._handle_errors("fatal", charge_budget=False)
    assert attempts == [False]
    assert ex.request_accumulated == []
    ((request_id, response),) = ex._enqueue_responses.call_args.args[0]
    assert request_id == 7 and response.error_msg == "fatal"
    assert ex.executor_request_queue.get_request_queue().get_nowait().is_shutdown_request
    assert ex.executor_request_queue.get_request_queue_size() == 0
    ex._disagg_coordinator.has_retiring_gen_receives = False
    ex._has_pending_native_sends = Mock(return_value=True)
    ex._has_pending_connector_transfers = Mock(return_value=False)
    assert not ex.should_stop_processing
    ex._can_queue.return_value = (False, False)
    ex._revert_unexecuted_alloc = Mock()
    ex._executor_loop_overlap()
    ex._disagg_coordinator.pace_idle.assert_called_once()
    ex._has_pending_native_sends.return_value = False
    assert ex.should_stop_processing


@pytest.mark.parametrize("fatal_rank", [0, 1])
def test_early_host_fatal_broadcasts_shutdown_after_drain(monkeypatch, fatal_rank):
    """A health request can exhaust one rank's error budget outside the CTX fast path."""
    group = FakeDistGroup(world_size=2, tp_size=2)
    executors = [
        _executor(monkeypatch, [], finish_first=False, previous=None, batch=_batch())
        for _ in range(2)
    ]

    def run(rank):
        ex = executors[rank]
        ex.dist = group.rank(rank)
        ex._early_host_work = True
        ex._response_channel = None
        ex._disagg_coordinator.has_retiring_gen_receives = False
        ex.waiting_queue = FCFSWaitingQueue()
        ex.control_requests = []
        ex.async_transfer_manager = Mock()
        ex.async_transfer_manager.requests_in_transfer.return_value = {}
        ex.executor_request_queue = ExecutorRequestQueue(ex.dist, 8, False, 0)
        ex.request_broadcaster = RequestBroadcaster(ex.dist, ex.hang_detector)
        ex._handle_special_queue_items = Mock(wraps=ex._handle_special_queue_items)
        # One rank still has work. Neither rank may park in the idle probe.
        ex._fetch_and_enqueue_requests(ex.waiting_queue, rank)
        ex._handle_special_queue_items.assert_not_called()
        if rank == 0:
            ex.executor_request_queue.enqueue_cancel_request(11)
        ex._fetch_and_enqueue_requests(ex.waiting_queue, rank)
        assert ex.canceled_req_ids == [11]
        ex.canceled_req_ids.clear()
        ex._handle_special_queue_items.reset_mock()
        if rank == fatal_rank:
            ex._fatal_error = RuntimeError("fatal")
            ex._handle_errors("fatal", charge_budget=False)
        ex._fetch_and_enqueue_requests(ex.waiting_queue, 0)
        (marker,) = ex._handle_special_queue_items.call_args.args[0]
        assert marker.is_shutdown_request
        assert not ex.executor_request_queue.can_enqueue_request()
        return ex.should_stop_processing

    assert group.run(run) == [True, True]
