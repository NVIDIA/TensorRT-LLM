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

import queue
import threading
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import torch

from tensorrt_llm._torch.pyexecutor.py_executor import (
    OVERLAP_CTX_FINISH_FIRST_ENV,
    BatchState,
    PyExecutor,
    SamplerWaitError,
    _overlap_ctx_finish_first_enabled,
)
from tensorrt_llm._torch.pyexecutor.scheduler.scheduler import ScheduledRequests
from tensorrt_llm.bindings.executor import FinishReason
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


@pytest.mark.parametrize(
    "env,role,overlap_off,pp_size,transceiver,is_kv_v2,enabled",
    [
        ("1", "context", False, 1, True, True, True),
        ("0", "context", False, 1, True, True, False),
        ("1", "generation", False, 1, True, True, False),
        ("1", "context", True, 1, True, True, False),
        ("1", "context", False, 2, True, True, False),
        ("1", "context", False, 1, False, True, False),
        ("1", "context", False, 1, True, False, False),
    ],
    ids=["on", "env-off", "generation", "non-overlap", "pp", "no-transceiver", "v1-kv-manager"],
)
def test_finish_first_only_on_a_context_overlap_server(
    monkeypatch, env, role, overlap_off, pp_size, transceiver, is_kv_v2, enabled
):
    monkeypatch.setenv(OVERLAP_CTX_FINISH_FIRST_ENV, env)
    llm_args = SimpleNamespace(env_overrides={_DISAGG_ROLE_ENV: role})
    assert (
        _overlap_ctx_finish_first_enabled(
            object() if transceiver else None,
            llm_args,
            overlap_off,
            pp_size,
            is_kv_manager_v2=is_kv_v2,
        )
        is enabled
    )


def _executor(monkeypatch, calls: list, *, finish_first: bool, previous, batch, attention_dp=False):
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

    executor = object.__new__(PyExecutor)
    executor._overlap_ctx_finish_first = finish_first
    executor.device_id = 0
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
        tp_size=2 if attention_dp else 1,
        cp_size=1,
        world_size=2 if attention_dp else 1,
        has_pp=lambda: False,
    )
    executor._allgather_model_parallel_status = lambda value: [value]
    executor.model_engine = SimpleNamespace(attn_metadata=None, kv_cache_dtype_byte_size=None)
    executor.previous_batch = previous
    executor.active_requests = [r for r in batch.all_requests()]
    executor.waiting_queue = []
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
    executor._send_kv_async = record("send_kv")
    executor._flush_pending_transfer_responses = record("flush")
    executor._enqueue_responses = record("enqueue_responses")
    executor._handle_canceled_requests = record("handle_canceled")
    executor._update_request_states = record("update_request_states")
    executor._update_v2_context_resources = record("commit_context")
    executor._commit_kv_cache_stats = record("kv_stats")
    executor._update_v2_generation_resources = record("generation_resources")

    def handle_responses(*, emit_first_iter: bool, exclude_request_obj_ids=None) -> list:
        calls.append("handle_responses")
        # Like the real pass: every non-excluded attention-DP dummy it sees is terminated.
        for request in list(executor.active_requests):
            if exclude_request_obj_ids and id(request) in exclude_request_obj_ids:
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


def test_default_overlap_finishes_the_previous_batch_after_the_forward(monkeypatch):
    calls = []
    previous, batch = _pending(_request(1)), _batch(_request(2))
    executor = _executor(monkeypatch, calls, finish_first=False, previous=previous, batch=batch)

    PyExecutor._executor_loop_overlap(executor)

    assert _first_pass(calls) == [
        "schedule",
        "forward",
        "update_requests",
        "send_kv",
        "flush",
        "sample",
        "update_request_states",
        "commit_context",
        "kv_stats",
        "generation_resources",
        "handle_canceled",
        "handle_responses",
        "enqueue_responses",
        "update_resources",
    ]
    assert executor.previous_batch.scheduled_requests is batch


def test_finish_first_finishes_the_previous_batch_before_the_forward(monkeypatch):
    calls = []
    previous, batch = _pending(_request(1)), _batch(_request(2))
    executor = _executor(monkeypatch, calls, finish_first=True, previous=previous, batch=batch)

    PyExecutor._executor_loop_overlap(executor)

    assert _first_pass(calls) == [
        "schedule",
        "update_requests",
        "send_kv",
        "kv_stats",
        "flush",
        "generation_resources",
        "handle_responses",
        "enqueue_responses",
        "update_resources",
        "forward",
        "flush",
        "sample",
        "update_request_states",
        "commit_context",
        # Cancellations wait for the forward of the batch a cancelled request may be in.
        "handle_canceled",
    ]
    # The forwarded batch is the next pass's previous batch, as in the default loop.
    assert executor.previous_batch.scheduled_requests is batch


def test_finish_first_without_a_previous_batch_still_joins_the_response_gather(monkeypatch):
    calls = []
    batch = _batch(_request(2))
    executor = _executor(monkeypatch, calls, finish_first=True, previous=None, batch=batch)

    PyExecutor._executor_loop_overlap(executor)

    first = _first_pass(calls)
    assert first[: first.index("forward")] == ["schedule", "flush", "enqueue_responses"]
    assert first.count("enqueue_responses") == 1
    assert "update_requests" not in first


def test_finish_first_keeps_the_next_batch_padding_dummy(monkeypatch):
    """The finished batch's response pass must not terminate the padding dummy the next forward
    runs; _update_request_states terminates it after that forward."""
    calls = []
    dummy = _request(-1, dummy=True)
    previous, batch = _pending(_request(1)), _batch(_request(2), dummy)
    executor = _executor(monkeypatch, calls, finish_first=True, previous=previous, batch=batch)
    seen_at_forward = []
    forward = executor._forward_step

    def forward_step(*args, **kwargs):
        seen_at_forward.extend(executor.active_requests)
        return forward(*args, **kwargs)

    executor._forward_step = forward_step

    PyExecutor._executor_loop_overlap(executor)

    assert ("terminate_dummy", -1) not in _first_pass(calls)
    assert any(r is dummy for r in seen_at_forward)


@pytest.mark.parametrize("has_previous", [True, False], ids=["active-rank", "empty-rank"])
def test_finish_first_delivers_staged_responses_before_launch(monkeypatch, has_previous):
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
    previous = _pending(prev_req) if has_previous else None
    batch = _batch(curr_req)
    executor = _executor(
        monkeypatch, [], finish_first=True, previous=previous, batch=batch, attention_dp=True
    )
    if has_previous:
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
    executor.dist.mapping = Mapping(world_size=2, tp_size=2)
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

    def gather(responses):
        events.append(("gather", list(responses)))
        return [responses, []]

    executor.dist.tp_gather = gather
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

    expected = (
        [("gather", [first_token]), ("deliver", [first_token])]
        if has_previous
        else [("gather", [])]
    )
    expected.extend(
        [
            ("gather", [before]),
            ("terminate", 10),
            ("deliver", [before]),
            ("forward", 5),
            ("gather", [after]),
            ("terminate", 11),
        ]
    )
    assert events[: len(expected)] == expected


@pytest.mark.parametrize("finish_first", [False, True], ids=["default", "finish-first"])
def test_attention_dp_ranks_issue_the_same_response_collectives(monkeypatch, finish_first):
    """A rank with a previous batch (with no ready responses) and a rank without one enter every
    transport-level collective (status votes and dist.tp_gather) in the exact same order."""
    transcripts = []
    for has_previous in (True, False):
        calls = []
        prev_req = _request(1)
        prev_req.py_decoding_iter = 2
        prev_req.py_draft_tokens = []
        prev_req.is_finished = False
        prev_req.py_kv_transfer_timed_out = False
        prev_req.is_generation_only_request = False
        prev_req.streaming = False
        prev_req.return_perf_metrics = False
        curr_req = _request(2)
        curr_req.py_decoding_iter = 1
        curr_req.py_draft_tokens = []
        curr_req.is_finished = False
        curr_req.py_kv_transfer_timed_out = False
        curr_req.is_generation_only_request = False
        curr_req.streaming = False
        curr_req.return_perf_metrics = False
        previous = _pending(prev_req) if has_previous else None
        executor = _executor(
            monkeypatch,
            calls,
            finish_first=finish_first,
            previous=previous,
            batch=_batch(curr_req),
            attention_dp=True,
        )
        if has_previous:
            executor.active_requests.insert(0, prev_req)
        executor.dist.rank = 0
        executor.dist.mapping = Mapping(world_size=2, tp_size=2)
        executor.force_terminate_ctx_for_partial_reuse = False
        executor.first_content_emit_iters = 1
        executor.stream_interval = 1
        executor.kv_cache_manager = SimpleNamespace(has_pending_preemption=lambda: False)
        executor._stage_responses = False
        executor._staged_responses = []
        executor._response_channel = SimpleNamespace(route=list, deliver=lambda _r: None)
        del (
            executor._handle_responses,
            executor._flush_pending_transfer_responses,
            executor._enqueue_responses,
        )

        def _track_vote(payload, _calls=calls):
            _calls.append("mp_vote")
            return [payload, payload]

        def _track_gather(responses, _calls=calls):
            _calls.append(("tp_gather", list(responses)))
            return [list(responses), []]

        executor._allgather_model_parallel_status = _track_vote
        executor.dist.tp_gather = _track_gather
        PyExecutor._executor_loop_overlap(executor)
        transcripts.append(
            [
                c
                for c in _first_pass(calls)
                if c in ("mp_vote", "forward") or (isinstance(c, tuple) and c[0] == "tp_gather")
            ]
        )
    assert any(isinstance(c, tuple) and c[0] == "tp_gather" for c in transcripts[0])
    assert transcripts[0] == transcripts[1]


def test_finish_first_two_consecutive_batches_publish_cancellation_and_retire(monkeypatch):
    """Under finish-first, a cancellation arriving for an unfinished request from the previous
    batch is applied after the next batch's forward launches, and the following response sweep
    publishes its cancellation response and retires its resources."""
    calls = []
    req1 = _request(1)
    req2 = _request(2)
    req3 = _request(3)
    batch2 = _batch(req2)
    batch3 = _batch(req3)
    executor = _executor(
        monkeypatch, calls, finish_first=True, previous=_pending(req1), batch=batch2
    )
    executor.active_requests = [req1, req2]
    # req1 belongs exclusively to previous_batch (canceled before its response sweep so no
    # extra streaming token leaks); req2 belongs to current batch2 and req3 is unscheduled —
    # both stay deferred until after batch2's forward.
    executor.canceled_req_ids = [req1.py_request_id, req2.py_request_id, req3.py_request_id]
    canceled_ids = set()
    published = []
    retired = []

    passes = iter([(batch2, None), (batch3, None)])

    def prepare_and_schedule(*, defer_gen_receives):
        calls.append("schedule")
        nxt = next(passes, (None, None))
        if nxt[0] is batch3:
            executor.active_requests.append(req3)
        return nxt

    def handle_canceled(*, only_request_ids=None):
        if only_request_ids is not None:
            selected = [cid for cid in executor.canceled_req_ids if cid in only_request_ids]
            if not selected:
                return
            calls.append(("handle_canceled", selected))
            canceled_ids.update(selected)
            executor.canceled_req_ids[:] = [
                cid for cid in executor.canceled_req_ids if cid not in only_request_ids
            ]
        else:
            calls.append(("handle_canceled", list(executor.canceled_req_ids)))
            canceled_ids.update(executor.canceled_req_ids)
            executor.canceled_req_ids.clear()

    def handle_responses(*, emit_first_iter: bool, exclude_request_obj_ids=None) -> list:
        calls.append(("handle_responses", sorted(canceled_ids)))
        for req in list(executor.active_requests):
            if exclude_request_obj_ids and id(req) in exclude_request_obj_ids:
                continue
            if req.py_request_id in canceled_ids:
                published.append(req.py_request_id)
                retired.append(req.py_request_id)
                executor.active_requests.remove(req)
                canceled_ids.remove(req.py_request_id)
        executor._enqueue_responses([])
        return []

    executor._prepare_and_schedule_batch = prepare_and_schedule
    executor._handle_canceled_requests = handle_canceled
    executor._handle_responses = handle_responses

    PyExecutor._executor_loop_overlap(executor)

    assert published == [1, 2]
    assert retired == [1, 2]
    assert canceled_ids == {3}
    assert all(req.py_request_id not in (1, 2) for req in executor.active_requests)
    # req1 (previous-only) is canceled and published before batch 2's forward;
    # req2 (current batch 2) and req3 (unscheduled) stay deferred until after batch 2's forward;
    # req3 remains protected while batch 3 is the current batch on pass 2.
    first_fwd = calls.index("forward")
    cancel1_idx = calls.index(("handle_canceled", [1]))
    publish1_idx = calls.index(("handle_responses", [1]))
    cancel2_idx = calls.index(("handle_canceled", [2, 3]))
    publish2_idx = calls.index(("handle_responses", [2, 3]))
    assert cancel1_idx < publish1_idx < first_fwd < cancel2_idx < publish2_idx


def test_finish_first_skips_forward_when_previous_sampling_fails(monkeypatch):
    """If sampling the previous batch fails inside _finish_previous_batch_before_forward
    (and _handle_errors tears down active_requests including the prepared next batch),
    the loop skips _forward_step for the invalidated batch instead of using freed KV slots."""
    calls = []
    req1 = _request(1)
    req2 = _request(2)
    batch2 = _batch(req2)
    executor = _executor(
        monkeypatch, calls, finish_first=True, previous=_pending(req1), batch=batch2
    )
    executor.active_requests = [req1, req2]

    def fail_update(sample_state, resource_manager=None, *, defer_error_handling=False):
        calls.append("update_failed")
        executor.active_requests.clear()
        return False

    executor._update_requests = fail_update
    PyExecutor._executor_loop_overlap(executor)
    assert "update_failed" in calls
    assert "forward" not in calls
    assert executor.previous_batch is None


def test_finish_first_falls_back_when_previous_and_current_share_request_id(monkeypatch):
    """When previous and current batches share a non-dummy request ID (e.g. chunked prefill),
    finish-first falls back to default overlap order so forward runs before previous send/close."""
    calls = []
    shared = _request(7)
    executor = _executor(
        monkeypatch, calls, finish_first=True, previous=_pending(shared), batch=_batch(shared)
    )
    PyExecutor._executor_loop_overlap(executor)
    first = _first_pass(calls)
    assert first.index("forward") < first.index("send_kv")
    assert first.index("forward") < first.index("handle_responses")


def test_finish_first_peer_sampling_failure_aligns_teardown_and_fatal_decision(monkeypatch):
    """In multi-rank ADP finish-first, when a peer rank fails sampling:
    - non-fatal peer error (including during graceful shutdown is_shutdown=True) runs matching
      non-fatal teardown with charge_budget=False, never fabricates _fatal_error, and never raises;
    - budget-exhausted fatal peer error propagates _fatal_error and passes
      fatal_is_collective_aligned=True so all ADP ranks publish & exit cleanly together."""
    for peer_fatal, graceful_drain in ((False, False), (False, True), (True, False)):
        calls = []
        req1 = _request(1)
        req2 = _request(2)
        executor = _executor(
            monkeypatch,
            calls,
            finish_first=True,
            previous=_pending(req1),
            batch=_batch(req2),
            attention_dp=True,
        )
        executor.active_requests = [req1, req2]
        executor._fatal_error = None
        executor.is_shutdown = graceful_drain
        votes = iter([[True, True], [(True, False), (False, peer_fatal)]])
        executor._allgather_model_parallel_status = lambda value: next(votes)
        executor._update_requests = (
            lambda sample_state, resource_manager=None, *, defer_error_handling=False: (
                calls.append("update_ok") or ((True, None) if defer_error_handling else True)
            )
        )
        handled = []

        def handle_errors(msg, *, charge_budget=True, fatal_is_collective_aligned=False):
            handled.append(
                (msg, charge_budget, executor._fatal_error is not None, fatal_is_collective_aligned)
            )
            if executor._fatal_error is not None:
                executor.is_shutdown = True
            executor.active_requests.clear()

        executor._handle_errors = handle_errors
        PyExecutor._executor_loop_overlap(executor)
        assert "update_ok" in calls
        assert "forward" not in calls
        assert len(handled) == 1
        assert handled[0][1] is False  # never re-charges healthy peer's error budget
        assert handled[0][2] is peer_fatal
        assert handled[0][3] is peer_fatal  # ADP synchronized fatal aligns collectives
        assert (executor._fatal_error is not None) is peer_fatal
        assert executor.active_requests == []
        assert executor.previous_batch is None


def test_finish_first_falls_back_for_cross_batch_parent_and_child_sequences(monkeypatch):
    """When parent (id=100) is in previous_batch and child (id=101, parent=100) is in
    scheduled_batch, disjoint compares logical parent IDs and falls back to default overlap
    order so parent cancellation [100] is never swallowed before the child is handled."""
    calls = []
    parent = _request(100)
    child = _request(101, is_child=True, parent_request_id=100)
    executor = _executor(
        monkeypatch, calls, finish_first=True, previous=_pending(parent), batch=_batch(child)
    )
    executor.active_requests = [parent, child]
    executor.canceled_req_ids = [100]
    PyExecutor._executor_loop_overlap(executor)
    first = _first_pass(calls)
    assert first.index("forward") < first.index("send_kv")
    assert first.index("forward") < first.index("handle_responses")


def test_finish_first_passes_none_previous_tensors_and_defers_encoder_until_ready(monkeypatch):
    """When finish-first completes previous_batch before launching forward:
    1) _forward_step receives previous_tensors_device=None (preventing stale spec-decode asserts);
    2) if finish-first aborts on sampling failure, _submit_encoder_step is never invoked."""
    calls = []
    seen_prev_tensors = []
    req1 = _request(1)
    req2 = _request(2)
    enc = _request(3)
    batch2 = _batch(req2)
    batch2.encoder_requests = [enc]
    prev = _pending(req1)
    prev.sample_state.device = object()  # non-None stale device tensors from previous batch

    executor = _executor(monkeypatch, calls, finish_first=True, previous=prev, batch=batch2)
    executor.active_requests = [req1, req2]
    executor._submit_encoder_step = MagicMock()

    def _fwd(scheduled, prev_tensors=None):
        calls.append("forward")
        seen_prev_tensors.append(prev_tensors)
        return {"logits": None}

    executor._forward_step = _fwd
    PyExecutor._executor_loop_overlap(executor)
    assert seen_prev_tensors == [None]
    executor._submit_encoder_step.assert_called_once_with([enc])

    # Now fail previous sampling: encoder step must NOT be submitted for invalidated batch2.
    calls2 = []
    batch2_fail = _batch(_request(20))
    batch2_fail.encoder_requests = [_request(30)]
    executor2 = _executor(
        monkeypatch, calls2, finish_first=True, previous=_pending(_request(10)), batch=batch2_fail
    )
    executor2.active_requests = list(batch2_fail.all_requests())
    executor2._submit_encoder_step = MagicMock()
    executor2._update_requests = lambda s, r=None, *, defer_error_handling=False: (
        (False, "transient sampler error") if defer_error_handling else False
    )
    executor2._error_budget = SimpleNamespace(consume=lambda _msg: False, budget=1.0)
    executor2._fatal_error = None
    executor2._handle_errors = MagicMock()
    PyExecutor._executor_loop_overlap(executor2)
    assert "forward" not in calls2
    executor2._submit_encoder_step.assert_not_called()


def test_scoped_handle_canceled_and_responses_preserve_active_fcfs_and_unselected_cancels():
    """Real PyExecutor._handle_canceled_requests(only_request_ids=...) and
    PyExecutor._handle_responses(exclude_request_obj_ids=...) leave scheduled_batch in place
    (preserving FCFS order) and keep unselected cancellations untouched."""
    r_prev = SimpleNamespace(
        py_request_id=1,
        is_child=False,
        parent_request_id=1,
        is_attention_dp_dummy=False,
        py_kv_transfer_timed_out=False,
        py_kv_transfer_committed_cause=None,
        py_decoding_iter=1,
        finish_by_reason=MagicMock(),
        is_finished=True,
        is_generation_only_request=False,
        state=None,
    )
    r_curr = SimpleNamespace(
        py_request_id=2,
        is_child=False,
        parent_request_id=2,
        is_attention_dp_dummy=False,
        is_finished=False,
    )
    r_other = SimpleNamespace(
        py_request_id=3,
        is_child=False,
        parent_request_id=3,
        is_attention_dp_dummy=False,
        is_finished=False,
    )
    removed_waiting = []
    executor = object.__new__(PyExecutor)
    executor.active_requests = [r_curr, r_prev, r_other]
    executor.canceled_req_ids = [1, 2, 3]
    executor.waiting_queue = SimpleNamespace(
        remove_by_ids=lambda ids: removed_waiting.append(set(ids))
    )
    executor.kv_cache_transceiver = None
    executor.kv_connector_manager = None
    executor._try_cancel_request = lambda req: True
    PyExecutor._handle_canceled_requests(executor, only_request_ids={1})
    assert removed_waiting == [{1}]
    r_prev.finish_by_reason.assert_called_once_with(FinishReason.CANCELLED)
    # Unselected IDs [2, 3] remain intact for the post-forward cancellation pass.
    assert executor.canceled_req_ids == [2, 3]
    # Active list order was never mutated (r_curr stays ahead of r_other).
    assert [r.py_request_id for r in executor.active_requests] == [2, 1, 3]


def test_real_handle_responses_excludes_scheduled_batch_and_preserves_fcfs_order():
    """Real PyExecutor._handle_responses(exclude_request_obj_ids=...) skips excluded requests
    (including current-batch ADP dummies and encoder requests) while preserving exact FCFS order."""
    d_curr = SimpleNamespace(
        py_request_id=99,
        is_attention_dp_dummy=True,
        py_kv_transfer_timed_out=False,
        is_finished=False,
    )
    r_curr = SimpleNamespace(
        py_request_id=2,
        is_attention_dp_dummy=False,
        py_kv_transfer_timed_out=False,
        is_finished=True,  # even if marked finished, exclusion skips it before termination
    )
    d_prev = SimpleNamespace(
        py_request_id=98,
        is_attention_dp_dummy=True,
        py_kv_transfer_timed_out=False,
        is_finished=False,
    )
    r_other = SimpleNamespace(
        py_request_id=3,
        is_attention_dp_dummy=False,
        py_kv_transfer_timed_out=False,
        py_kv_transfer_committed_cause=None,
        py_decoding_iter=2,
        py_draft_tokens=None,
        is_generation_only_request=False,
        is_finished=False,
        return_perf_metrics=False,
        state=None,
        create_response=lambda *a, **k: None,
    )
    terminated = []
    enqueued = []
    executor = object.__new__(PyExecutor)
    executor.dist = SimpleNamespace(rank=0, world_size=1)
    executor.enable_attention_dp = False
    executor.gather_all_responses = False
    executor.kv_cache_transceiver = None
    executor.force_terminate_ctx_for_partial_reuse = False
    executor.first_content_emit_iters = 1
    executor.stream_interval = 10
    executor.active_requests = [r_curr, d_curr, d_prev, r_other]
    executor.perf_manager = SimpleNamespace(enabled=False, get_timestamp=lambda: 0.0)
    executor._has_pending_preemption = lambda: False
    executor._enqueue_responses = lambda resps: enqueued.append(list(resps))
    executor._terminate_requests = lambda reqs: terminated.extend(reqs)
    executor._disagg_coordinator = SimpleNamespace(fail_timed_out=lambda reqs: None)

    finished = PyExecutor._handle_responses(
        executor, emit_first_iter=False, exclude_request_obj_ids={id(r_curr), id(d_curr)}
    )
    # Only d_prev was terminated; r_curr and d_curr stayed in place in original FCFS order.
    assert terminated == [d_prev]
    assert finished == [d_prev]
    assert executor.active_requests == [r_curr, d_curr, r_other]


def test_real_handle_responses_excludes_ended_group_survivor_in_scheduled_batch():
    """Real PyExecutor._handle_responses(exclude_request_obj_ids=...) must not reap a surviving
    sibling of an ended sequence group while that sibling is in the scheduled batch about to run."""
    group = SimpleNamespace(id="grp-1")
    r_curr_sibling = SimpleNamespace(
        py_request_id=10,
        py_sequence_group=group,
        is_attention_dp_dummy=False,
        py_kv_transfer_timed_out=False,
        is_disagg_context_transmission_state=False,
        is_disagg_context_complete_state=False,
        is_context_init_state=False,
        is_finished=False,
        state=None,
    )
    r_prev_sibling = SimpleNamespace(
        py_request_id=11,
        py_sequence_group=group,
        is_attention_dp_dummy=False,
        py_kv_transfer_timed_out=False,
        is_disagg_context_transmission_state=False,
        is_disagg_context_complete_state=False,
        is_context_init_state=False,
        is_finished=False,
        state=None,
    )
    terminated = []
    executor = object.__new__(PyExecutor)
    executor.dist = SimpleNamespace(rank=0, world_size=1)
    executor.enable_attention_dp = False
    executor.gather_all_responses = False
    executor.kv_cache_transceiver = None
    executor.force_terminate_ctx_for_partial_reuse = False
    executor.first_content_emit_iters = 1
    executor.stream_interval = 10
    executor.active_requests = [r_curr_sibling, r_prev_sibling]
    executor._ended_groups = {id(group): group}
    executor.perf_manager = SimpleNamespace(enabled=False, get_timestamp=lambda: 0.0)
    executor._has_pending_preemption = lambda: False
    executor._transfer_owns_request_blocks = lambda req: False
    executor._enqueue_responses = lambda resps: None
    executor._terminate_requests = lambda reqs: terminated.extend(reqs)
    executor._disagg_coordinator = SimpleNamespace(fail_timed_out=lambda reqs: None)

    finished = PyExecutor._handle_responses(
        executor, emit_first_iter=False, exclude_request_obj_ids={id(r_curr_sibling)}
    )
    assert terminated == [r_prev_sibling]
    assert finished == [r_prev_sibling]
    assert executor.active_requests == [r_curr_sibling]


def test_emit_overlap_first_token_responses_skips_nonfinite_and_guided_failures():
    """_emit_overlap_first_token_responses skips both guided and non-finite logits failures."""
    req_ok = _request(1)
    req_bad = _request(2)
    req_guided = _request(3)
    sample_state = SimpleNamespace(
        requests=[req_ok, req_bad, req_guided],
        nonfinite_requests=[req_bad],
    )
    batch = BatchState(
        scheduled_requests=_batch(req_ok, req_bad, req_guided),
        sample_state=sample_state,
    )
    seen = []
    ex = object.__new__(PyExecutor)
    ex.capturable_guided_decoder = None
    ex._take_capturable_guided_failures = lambda b: [(3, "grammar error")]
    ex._emit_first_token_responses = lambda sr, *, skip_request_ids: seen.append(
        set(skip_request_ids)
    )
    PyExecutor._emit_overlap_first_token_responses(ex, batch)
    assert seen == [{2, 3}]


def test_process_previous_batch_does_not_replay_handle_responses_on_internal_type_error():
    """An internal TypeError raised inside _handle_responses (e.g. a model release callback)
    must propagate instead of being misclassified as a legacy signature mismatch and replaying
    the sweep without exclude_request_obj_ids."""
    ex = object.__new__(PyExecutor)
    ex.previous_batch = _pending(_request(1))
    ex.enable_early_first_token_response = False
    ex._update_v2_generation_resources = lambda *a, **k: None
    ex._handle_nonfinite_logits = lambda *a, **k: None
    ex._handle_guided_decoder_errors = lambda *a, **k: None
    ex._take_capturable_guided_failures = lambda *a, **k: []
    ex._merge_pending_transfer_responses = lambda *a, **k: False
    calls = []

    def _boom(*, emit_first_iter: bool = True, exclude_request_obj_ids=None):
        calls.append(exclude_request_obj_ids)
        raise TypeError("internal release_request_state bug")

    ex._handle_responses = _boom
    with pytest.raises(TypeError, match="internal release_request_state bug"):
        PyExecutor._process_previous_batch(
            ex,
            _batch(_request(2)),
            cancel_request_ids=set(),
            exclude_response_obj_ids={12345},
        )
    assert calls == [{12345}]


def test_real_handle_errors_vote_before_teardown_graceful_drain_and_adp_fatal(monkeypatch):
    """Drive the REAL PyExecutor._handle_errors (unmocked!) and real ErrorBudget through
    _finish_previous_batch_before_forward on a 2-rank ADP simulation:
    1) Graceful shutdown (is_shutdown=True, _fatal_error=None) + 1-rank non-fatal sampler error
       must NOT fabricate _fatal_error and must NOT raise (would deadlock peer in tp_gather).
    2) Exhausted error budget on rank 0 must vote fatal BEFORE calling _handle_errors so both
       ranks enter _handle_errors(..., fatal_is_collective_aligned=True) without raising.
    3) Immediate-fatal CUDA error on non-ADP TP raises fail-stop without re-entering allgather."""
    from tensorrt_llm._torch.pyexecutor.error_classification import ErrorBudget

    def _make_real_error_rank(
        rank: int,
        *,
        graceful_drain: bool,
        budget_size: float,
        attention_dp: bool = True,
        err_msg: str = "transient bad logits",
    ):
        ex = object.__new__(PyExecutor)
        ex.dist = SimpleNamespace(rank=rank, world_size=2, tp_size=2, cp_size=1)
        ex.enable_attention_dp = attention_dp
        ex.is_shutdown = graceful_drain
        ex._fatal_error = None
        ex._error_budget = ErrorBudget(budget=budget_size)
        ex.waiting_queue = []
        ex.executor_request_queue = SimpleNamespace(
            get_request_queue=queue.Queue, enqueue_shutdown_request=lambda: None
        )
        ex.request_accumulated = []
        ex.kv_cache_transceiver = None
        ex._disagg_coordinator = MagicMock()
        ex.gather_all_responses = True
        ex.enable_iter_perf_stats = False
        ex.is_warmup = False
        ex._pending_transfer_responses = []
        ex._pending_response_terminations = []
        ex._staged_responses = []
        enqueued_batches = []
        ex._enqueue_responses = lambda resps: enqueued_batches.append(list(resps))
        ex._flush_staged_responses = lambda: None
        ex._wait_for_model_engine_input_copy = lambda: None
        ex._terminate_request = lambda req: None
        ex.perf_manager = SimpleNamespace(release_forward_timing_events=lambda *a: None)
        ex.has_previous_draft_tokens = True
        ex.previous_batch = _pending(_request(10 + rank))
        ex.active_requests = [
            SimpleNamespace(
                py_request_id=10 + rank,
                py_client_id=None,
                is_attention_dp_dummy=False,
                is_child=False,
                parent_request_id=10 + rank,
                state=None,
                finish_by_reason=lambda *a, **k: None,
                create_error_response=lambda msg: ("err", 10 + rank, msg),
            )
        ]
        ex.sampler = SimpleNamespace(
            update_requests=(
                (lambda *a, **k: (_ for _ in ()).throw(RuntimeError(err_msg)))
                if rank == 0
                else (lambda *a, **k: None)
            )
        )
        ex._accumulate_spec_dec_stats = lambda *a, **k: None
        return ex, enqueued_batches

    def _run_two_ranks(*, graceful_drain: bool, budget_size: float):
        r0, eq0 = _make_real_error_rank(0, graceful_drain=graceful_drain, budget_size=budget_size)
        r1, eq1 = _make_real_error_rank(1, graceful_drain=graceful_drain, budget_size=budget_size)
        barrier = threading.Barrier(2)
        slots = [None, None]
        results = [None, None]
        errors = [None, None]

        def _make_allgather(idx: int):
            def _ag(payload):
                slots[idx] = payload
                barrier.wait(timeout=5.0)
                snap = list(slots)
                barrier.wait(timeout=5.0)
                return snap

            return _ag

        r0._allgather_model_parallel_status = _make_allgather(0)
        r1._allgather_model_parallel_status = _make_allgather(1)

        def _worker(idx: int, ex: PyExecutor):
            try:
                results[idx] = PyExecutor._finish_previous_batch_before_forward(
                    ex, _batch(_request(20 + idx))
                )
            except BaseException as exc:  # pragma: no cover
                errors[idx] = exc

        t0 = threading.Thread(target=_worker, args=(0, r0))
        t1 = threading.Thread(target=_worker, args=(1, r1))
        t0.start()
        t1.start()
        t0.join(timeout=5.0)
        t1.join(timeout=5.0)
        assert not t0.is_alive() and not t1.is_alive(), "Deadlock in multi-rank finish-first"
        assert errors == [None, None], f"Unexpected exceptions: {errors}"
        return r0, r1, eq0, eq1, results

    # Case 1: graceful drain + non-fatal sampling error on rank 0 (budget has room)
    r0, r1, _eq0, _eq1, res = _run_two_ranks(graceful_drain=True, budget_size=1.0)
    assert res == [False, False]
    assert r0._fatal_error is None and r1._fatal_error is None
    assert r0.active_requests == [] and r1.active_requests == []
    # Both ranks buffered their error responses for the unified post-step flush (did NOT raise).
    assert len(r0._pending_transfer_responses) == 1
    assert len(r1._pending_transfer_responses) == 1

    # Case 2: error budget exhausted on rank 0 (0.05 - 0.1 < 0) -> coordinated fatal without raising
    r0f, r1f, eq0f, eq1f, resf = _run_two_ranks(graceful_drain=False, budget_size=0.05)
    assert resf == [False, False]
    assert r0f._fatal_error is not None and r1f._fatal_error is not None
    assert r0f.is_shutdown is True and r1f.is_shutdown is True
    assert r0f.active_requests == [] and r1f.active_requests == []
    # Both ranks ran collective-aligned _enqueue_responses the exact same number of times.
    assert len(eq0f) == len(eq1f) == 2

    # Case 3: immediate_fatal on non-ADP TP2 fails-stop without re-entering allgather.
    ex_imm, _ = _make_real_error_rank(
        0,
        graceful_drain=False,
        budget_size=1.0,
        attention_dp=False,
        err_msg="CUDA error: an illegal memory access was encountered",
    )
    ex_imm._allgather_model_parallel_status = MagicMock(
        side_effect=AssertionError("must not enter collective after immediate_fatal")
    )
    with pytest.raises(RuntimeError, match="illegal memory access"):
        PyExecutor._finish_previous_batch_before_forward(ex_imm, _batch(_request(99)))
    ex_imm._allgather_model_parallel_status.assert_not_called()


def test_finish_first_post_process_peer_fatal_and_non_fatal_abort_cleanup(monkeypatch):
    """Post-_process_previous_batch curr_alive vote must:
    1) propagate peer fatal errors so healthy ranks never deadlock in the next iteration
       (non-ADP drains locally; multi-rank ADP fails-stop without entering an unpaired gather);
    2) on non-fatal abort where local scheduled_batch requests survived, terminate committed ADP
       dummies, revert unexecuted V2 KV allocations, and pause surviving paused_requests."""
    from tensorrt_llm._torch.pyexecutor.error_classification import ErrorBudget

    # Case 1: non-ADP TP2, rank 0 hits fatal inside _process_previous_batch -> rank 1 drains.
    def _make_rank(rank: int, *, attention_dp: bool):
        ex = object.__new__(PyExecutor)
        ex.dist = SimpleNamespace(rank=rank, world_size=2, tp_size=2, cp_size=1)
        ex.enable_attention_dp = attention_dp
        ex.enable_early_first_token_response = False
        ex.speculation_gate = None
        ex.is_shutdown = False
        ex._fatal_error = None
        ex._error_budget = ErrorBudget(budget=1.0)
        ex.waiting_queue = []
        ex.executor_request_queue = SimpleNamespace(
            get_request_queue=queue.Queue, enqueue_shutdown_request=lambda: None
        )
        ex.request_accumulated = []
        ex.kv_cache_transceiver = None
        ex._disagg_coordinator = MagicMock()
        ex.gather_all_responses = True
        ex.enable_iter_perf_stats = False
        ex.is_warmup = False
        ex._pending_transfer_responses = []
        ex._pending_response_terminations = []
        ex._staged_responses = []
        enqueued_batches = []
        ex._enqueue_responses = lambda resps: enqueued_batches.append(list(resps))
        ex._flush_staged_responses = lambda: None
        ex._wait_for_model_engine_input_copy = lambda: None
        ex._terminate_request = lambda req: None
        ex._stage_mark = lambda *a: None
        ex._send_kv_async = lambda *a: None
        ex._commit_kv_cache_stats = lambda *a: None
        ex._flush_pending_transfer_responses = lambda merge=False: None
        ex.perf_manager = SimpleNamespace(compute_batch_gpu_times=lambda *a: None)
        req_prev = _request(10 + rank)
        req_curr = _request(20 + rank)
        for r in (req_prev, req_curr):
            r.py_client_id = None
            r.state = None
            r.finish_by_reason = lambda *a, **k: None
            r.create_error_response = lambda msg, rid=r.py_request_id: ("err", rid, msg)
        ex.active_requests = [req_prev, req_curr]
        ex.previous_batch = _pending(req_prev)
        sched_batch = _batch(req_curr)
        ex._update_requests = lambda s, defer_error_handling=False: (True, None)

        def _proc_prev(curr, cancel_request_ids=None, exclude_response_obj_ids=None):
            if rank == 0:
                ex._fatal_error = RuntimeError("fatal during teardown")
                ex.is_shutdown = True
                ex.active_requests.clear()
            else:
                ex.active_requests.remove(req_prev)

        ex._process_previous_batch = _proc_prev
        return ex, sched_batch, enqueued_batches

    for attention_dp in (False, True):
        r0, sb0, _eq0 = _make_rank(0, attention_dp=attention_dp)
        r1, sb1, eq1 = _make_rank(1, attention_dp=attention_dp)
        bar = threading.Barrier(2)
        slots = [None, None]
        for idx, ex in enumerate((r0, r1)):

            def _ag(payload, i=idx):
                slots[i] = payload
                bar.wait(timeout=5.0)
                snap = list(slots)
                bar.wait(timeout=5.0)
                return snap

            ex._allgather_model_parallel_status = _ag

        results = [None, None]
        errors = [None, None]

        def _run(i, ex, sb):
            try:
                results[i] = PyExecutor._finish_previous_batch_before_forward(ex, sb)
            except BaseException as exc:
                errors[i] = exc

        t0 = threading.Thread(target=_run, args=(0, r0, sb0))
        t1 = threading.Thread(target=_run, args=(1, r1, sb1))
        t0.start()
        t1.start()
        t0.join(timeout=5.0)
        t1.join(timeout=5.0)
        assert not t0.is_alive() and not t1.is_alive()
        assert errors[0] is None and results[0] is False
        assert r1._fatal_error is not None and r1.is_shutdown is True and r1.active_requests == []
        if attention_dp:
            assert errors[1] is r1._fatal_error
            # Rank 1 must NOT issue an unpaired ADP gather inside _handle_errors.
            assert eq1 == []
        else:
            assert errors[1] is None and results[1] is False

    # Case 2: non-fatal curr_alive=False abort in _executor_loop_overlap reverts surviving
    # scheduled_batch V2 allocs, terminates committed ADP dummy, pauses surviving
    # recompute_paused_requests, and skips _handle_canceled_requests() when sample_state is None
    # so surviving canceled requests are not stranded in active_requests.
    calls = []
    req_prev = _request(1)
    req_curr = _request(2)
    req_dummy = _request(99, dummy=True)
    req_paused = _request(3)
    req_paused.is_finished = False
    batch2 = _batch(req_curr, req_dummy)
    batch2.recompute_paused_requests = [req_paused]
    executor = _executor(
        monkeypatch,
        calls,
        finish_first=True,
        previous=_pending(req_prev),
        batch=batch2,
        attention_dp=True,
    )
    executor._is_kv_manager_v2 = True
    executor.active_requests = [req_prev, req_curr, req_dummy, req_paused]
    executor.canceled_req_ids = [2]
    cancel_scopes = []
    executor._handle_canceled_requests = lambda *, only_request_ids=None: cancel_scopes.append(
        only_request_ids
    )
    executor.inflight_req_ids = SimpleNamespace(
        erase=lambda rid: calls.append(("erase_inflight", rid))
    )
    executor._pending_recompute_pause_ids = set()
    reverted = []
    paused_v2 = []
    terminated = []
    executor._revert_unexecuted_alloc = lambda sb: reverted.append(
        [r.py_request_id for r in sb.all_requests()]
    )
    # Exercise the real PyExecutor._pause_recompute_paused_requests method.
    del executor._pause_recompute_paused_requests
    executor._pause_recompute_request = lambda r: paused_v2.append(r.py_request_id)
    executor._terminate_request = lambda r: terminated.append(r.py_request_id)
    # Disjoint vote passes, sample vote passes, post-process curr_alive vote fails (non-fatal).
    votes = iter([[True, True], [(True, False), (True, False)], [(True, False), (False, False)]])
    executor._allgather_model_parallel_status = lambda payload: next(votes)
    PyExecutor._executor_loop_overlap(executor)
    assert "forward" not in calls
    # Only the previous-batch scoped cancel pass ({1}) may run; the unscoped post-forward
    # _handle_canceled_requests() pass is skipped because sample_state is None.
    assert cancel_scopes == [{1}]
    assert executor.canceled_req_ids == [2]
    assert 99 in terminated
    assert all(not r.is_attention_dp_dummy for r in executor.active_requests)
    assert reverted == [[2]]
    assert paused_v2 == [3]

    # V1 KV manager keeps finish-first gated off even if the flag is set on the executor.
    calls_v1 = []
    executor_v1 = _executor(
        monkeypatch,
        calls_v1,
        finish_first=True,
        previous=_pending(_request(11)),
        batch=_batch(_request(12)),
    )
    executor_v1._is_kv_manager_v2 = False
    executor_v1._pause_requests = Mock()
    executor_v1._terminate_requests = Mock()
    PyExecutor._executor_loop_overlap(executor_v1)
    first_v1 = _first_pass(calls_v1)
    assert first_v1.index("forward") < first_v1.index("send_kv")
    assert first_v1.index("forward") < first_v1.index("handle_responses")


def test_finish_first_falls_back_when_previous_encoder_shares_logical_id_with_current(monkeypatch):
    """When previous_batch.scheduled_requests.encoder_requests shares a logical request ID with
    the current batch, finish-first falls back to default overlap order."""
    calls = []
    enc_req = _request(42)
    ctx_req = _request(42)
    prev_batch = ScheduledRequests()
    prev_batch.encoder_requests = [enc_req]
    prev_state = BatchState(
        scheduled_requests=prev_batch,
        sample_state=Mock(nonfinite_requests=[]),
    )
    executor = _executor(
        monkeypatch, calls, finish_first=True, previous=prev_state, batch=_batch(ctx_req)
    )
    PyExecutor._executor_loop_overlap(executor)
    first = _first_pass(calls)
    assert first.index("forward") < first.index("send_kv")
    assert first.index("forward") < first.index("handle_responses")


def test_finish_first_sampler_wait_error_failstops_before_voting(monkeypatch):
    """A sampler_event.synchronize() failure with a recoverable message raises SamplerWaitError
    and fail-stops before entering _allgather_mp_flags voting or reusing slots."""
    calls = []
    ex = _executor(
        monkeypatch,
        calls,
        finish_first=True,
        previous=BatchState(
            scheduled_requests=_batch(_request(1)),
            sample_state=SimpleNamespace(
                sampler_event=SimpleNamespace(
                    synchronize=lambda: (_ for _ in ()).throw(
                        RuntimeError("transient sampler sync failure")
                    )
                ),
                nonfinite_requests=[],
                requests=[],
            ),
        ),
        batch=_batch(_request(2)),
        attention_dp=True,
    )
    del ex._update_requests
    ex._fatal_error = None
    handled = []
    ex._handle_errors = lambda msg, *, charge_budget=True, fatal_is_collective_aligned=False: (
        handled.append((msg, charge_budget, fatal_is_collective_aligned, ex._fatal_error))
    )
    ex._allgather_model_parallel_status = MagicMock(
        side_effect=AssertionError("must not vote after sampler wait failure")
    )
    with pytest.raises(SamplerWaitError, match="transient sampler sync failure") as exc_info:
        PyExecutor._finish_previous_batch_before_forward(ex, _batch(_request(2)))
    assert ex._fatal_error is exc_info.value
    assert len(handled) == 1
    assert handled[0][1] is False
    assert handled[0][2] is False
    assert handled[0][3] is exc_info.value
    ex._allgather_model_parallel_status.assert_not_called()
