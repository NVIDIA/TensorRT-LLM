# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import types
from unittest.mock import Mock

import pytest
import torch
from _torch.pyexecutor.executor_test_utils import make_partial_executor
from _torch.pyexecutor.multimodal_utils import make_mm_request

from tensorrt_llm._torch.disaggregation.orchestration.coordinator import NoopDisaggCoordinator
from tensorrt_llm._torch.pyexecutor.executor_request_queue import ExecutorRequestQueue
from tensorrt_llm._torch.pyexecutor.py_executor import _UNBOUNDED_PAUSE_MAX_INPUT_LEN, PyExecutor
from tensorrt_llm._torch.pyexecutor.request_delivery import ResponseChannel
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm._torch.tensor_lru_cache import TensorLRUCache
from tensorrt_llm.bindings.executor import Request, SamplingConfig
from tensorrt_llm.bindings.internal.batch_manager import ReqIdsSet


class _StubRequest:
    def __init__(self, request_id: int = 7) -> None:
        self.request_id = request_id
        self.py_request_id = request_id
        self.is_dummy_request = False
        self.is_attention_dp_dummy = False
        self.is_cuda_graph_dummy = False
        self.is_finished = False
        self.is_child = False
        self.py_request_id_release_notified = False
        self.py_request_termination_requested = False
        self.py_request_terminated = False
        self.py_request_resources_released = False
        self.py_request_pp_termination_agreed = False
        self.reset_for_recompute = Mock()

    @property
    def is_dummy(self) -> bool:
        return self.is_attention_dp_dummy or self.is_cuda_graph_dummy or self.is_dummy_request


def _make_executor(handler: Mock | None) -> PyExecutor:
    executor = object.__new__(PyExecutor)
    executor.kv_connector_manager = None
    executor.enable_attention_dp = False
    executor.sampler = Mock()
    executor.model_engine = None
    executor.draft_model_engine = None
    executor._disagg_pp_termination_handler = handler
    executor._pending_recompute_pause_ids = set()
    executor._pending_transfer_responses = []
    executor._pending_response_terminations = []
    executor.inflight_req_ids = ReqIdsSet()
    executor.resource_manager = Mock()
    executor._prefetched_request_ids = set()
    executor._disagg_coordinator = NoopDisaggCoordinator()
    executor.gather_all_responses = False
    executor._overlap_request_id_holds = {}
    executor._overlap_deferred_request_id_releases = {}
    executor.dist = types.SimpleNamespace(rank=0, cp_size=1, pp_size=1, world_size=1)
    executor._response_channel = ResponseChannel()
    executor.executor_request_queue = Mock()
    executor.active_requests = []
    return executor


def test_recompute_pause_does_not_apply_executor_max_input_len() -> None:
    executor = types.SimpleNamespace(max_input_len=5)
    request = _StubRequest()

    PyExecutor._pause_recompute_request(executor, request)

    request.reset_for_recompute.assert_called_once_with(_UNBOUNDED_PAUSE_MAX_INPUT_LEN)


def test_recompute_pause_skips_request_finished_during_overlap() -> None:
    executor = _make_executor(None)
    request = _StubRequest()
    executor.active_requests = [request]
    scheduled_batch = ScheduledRequests()
    scheduled_batch.recompute_paused_requests = [request]

    executor._terminate_recompute_paused_requests(scheduled_batch)
    request.is_finished = True
    executor._pause_recompute_paused_requests(scheduled_batch)

    executor.resource_manager.free_resources.assert_called_once_with(request)
    executor.sampler.release_request.assert_called_once_with(request)
    request.reset_for_recompute.assert_not_called()


def test_recompute_pause_keeps_multimodal_inputs_for_replay() -> None:
    """A recompute-paused request replays its prefill, so pausing must leave its
    multimodal payload and its encoder-cache references in place."""
    cache = TensorLRUCache(16)
    request = make_mm_request(7, [4, 4], interleaved=True)
    state = request.py_mm_encoder_state
    cache_key = ("mm_transient", request.request_id, 1)
    cache.acquire(cache_key, 4, retain_after_release=False)
    cache.commit(cache_key, torch.ones(1))
    state.set_item_cache_key(1, cache_key, ready=True)
    # Paused after a first chunk that covered item 0.
    request.context_current_position = 2
    executor = make_partial_executor(
        model_engine=types.SimpleNamespace(mm_encoder_cache=cache),
        active_requests=[request],
    )
    scheduled_batch = ScheduledRequests()
    scheduled_batch.recompute_paused_requests = [request]

    executor._terminate_recompute_paused_requests(scheduled_batch)
    executor._pause_recompute_paused_requests(scheduled_batch)

    assert request.context_current_position == 0
    assert request.py_mm_encoder_state is state
    assert state.item_cache_keys == [None, cache_key]
    assert "image" in request.py_multimodal_data
    assert cache.stats().in_use_bytes == 4


def test_recompute_pause_defers_reset_until_pp_consensus() -> None:
    handler = Mock()
    executor = _make_executor(handler)
    request = _StubRequest()
    executor.active_requests = [request]
    executor._response_channel.result_wait_queues[request.py_request_id] = Mock()
    scheduled_batch = ScheduledRequests()
    scheduled_batch.recompute_paused_requests = [request]
    events = []
    executor.resource_manager.free_resources.side_effect = lambda _request: events.append("free")
    request.reset_for_recompute.side_effect = lambda _max_input_len: events.append("reset")

    executor._terminate_recompute_paused_requests(scheduled_batch)
    executor._pause_recompute_paused_requests(scheduled_batch)

    handler.terminate.assert_called_once_with(request)
    assert events == []
    executor.sampler.release_request.assert_not_called()
    assert request.py_request_id in executor._pending_recompute_pause_ids
    assert request.py_request_id in executor.inflight_req_ids
    assert request.py_request_id in executor._response_channel.result_wait_queues

    executor._progress_recompute_pause_termination_if_idle(0)
    handler.terminate_pending_requests.assert_called_once_with()

    executor._on_disagg_pp_termination(request)

    executor.sampler.release_request.assert_called_once_with(request)
    assert events == ["free", "reset"]
    assert request.py_request_id not in executor._pending_recompute_pause_ids
    assert request.py_request_id not in executor.inflight_req_ids
    assert request.py_request_id in executor._response_channel.result_wait_queues


def test_terminal_request_does_not_recompute_after_pp_consensus() -> None:
    executor = _make_executor(Mock())
    request = _StubRequest()
    request.is_finished = True
    executor.active_requests = [request]
    queue = ExecutorRequestQueue(executor.dist, 8, False, 0)
    native = Request(
        input_token_ids=[1],
        max_tokens=1,
        sampling_config=SamplingConfig(),
        disagg_request_id=request.py_request_id,
    )
    assert queue.enqueue_request(native, waiter=(executor._response_channel, Mock())) == 7
    executor.executor_request_queue = queue
    executor._pending_recompute_pause_ids.add(request.py_request_id)
    executor.inflight_req_ids.insert(request.py_request_id)

    executor._on_disagg_pp_termination(request)

    executor.resource_manager.free_resources.assert_called_once_with(request)
    executor.sampler.release_request.assert_called_once_with(request)
    request.reset_for_recompute.assert_not_called()
    assert request.py_request_id not in executor._pending_recompute_pause_ids
    assert request.py_request_id not in executor.inflight_req_ids
    assert request.py_request_id not in executor._response_channel.result_wait_queues
    assert queue.enqueue_request(native) == request.py_request_id


@pytest.mark.cpu_only
@pytest.mark.parametrize("pause_pending", [False, True])
def test_idle_pp_iteration_flushes_and_advances_termination_once(pause_pending: bool) -> None:
    """With no executed batch and none queued, buffered responses are flushed
    and the PP termination handler advances exactly once, whether or not a
    recompute pause is pending; an iteration that executed a batch leaves both
    to it."""
    handler = Mock()
    executor = _make_executor(handler)
    executor._flush_pending_transfer_responses = Mock()
    if pause_pending:
        executor._pending_recompute_pause_ids.add(7)

    executor._progress_idle_pp_iteration(1, can_queue=False)

    executor._flush_pending_transfer_responses.assert_not_called()
    handler.terminate_pending_requests.assert_not_called()

    executor._progress_idle_pp_iteration(0, can_queue=False)

    executor._flush_pending_transfer_responses.assert_called_once_with()
    handler.terminate_pending_requests.assert_called_once_with()


@pytest.mark.cpu_only
@pytest.mark.parametrize("pause_pending", [False, True])
def test_pipeline_refill_leaves_flush_and_termination_to_the_queued_batch(
    pause_pending: bool,
) -> None:
    """While the pipeline refills (a batch was queued, none has come back yet)
    the queued batch soon drives both, so no flush or termination hop is added
    to every refill iteration; a pending recompute pause still advances, as
    before."""
    handler = Mock()
    executor = _make_executor(handler)
    executor._flush_pending_transfer_responses = Mock()
    if pause_pending:
        executor._pending_recompute_pause_ids.add(7)

    executor._progress_idle_pp_iteration(0, can_queue=True)

    executor._flush_pending_transfer_responses.assert_not_called()
    assert handler.terminate_pending_requests.call_count == int(pause_pending)


@pytest.mark.cpu_only
def test_idle_pp_iteration_without_termination_handler_only_flushes() -> None:
    executor = _make_executor(None)
    executor._flush_pending_transfer_responses = Mock()

    executor._progress_idle_pp_iteration(0, can_queue=False)

    executor._flush_pending_transfer_responses.assert_called_once_with()
