# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Complete never-activated cancellation through native request/result objects.

The queue, fetch path and response handling are real. Admission, rank transport
and model/resource work are controlled boundaries; these CPU tests do not
qualify in-flight transfer cancellation or GPU/NIXL retirement.
"""

import datetime
import threading
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from tensorrt_llm._torch.disaggregation.orchestration.pp_termination import (
    DisaggPPTerminationHandler,
)
from tensorrt_llm._torch.pyexecutor.executor_request_queue import (
    ExecutorRequestQueue,
    RequestQueueItem,
)
from tensorrt_llm._torch.pyexecutor.llm_request import (
    ATTENTION_DP_DUMMY_REQUEST_ID,
    LlmRequest,
    LlmResponse,
    executor_request_to_llm_request,
)
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm._torch.pyexecutor.request_delivery import ResponseChannel
from tensorrt_llm._torch.pyexecutor.request_inputs import ExecutorRequest, PythonRequestInputs
from tensorrt_llm._torch.pyexecutor.scheduler import FCFSWaitingQueue, WaitingQueue
from tensorrt_llm._torch.pyexecutor.scheduler.adp_router import DefaultADPRouter
from tensorrt_llm._torch.pyexecutor.scheduler.waiting_queue import PriorityWaitingQueue
from tensorrt_llm.bindings.executor import (
    FinishReason,
    OutputConfig,
    Request,
    RequestType,
    SamplingConfig,
)
from tensorrt_llm.executor.base_worker import BaseWorker, pack_final_responses
from tensorrt_llm.executor.utils import PackedResponses

pytestmark = pytest.mark.cpu_only

ALL_REQUEST_TYPES = (
    RequestType.REQUEST_TYPE_CONTEXT_ONLY,
    RequestType.REQUEST_TYPE_CONTEXT_AND_GENERATION,
    RequestType.REQUEST_TYPE_GENERATION_ONLY,
)


def _request(
    *,
    client_id: int | None = 101,
    request_type: RequestType = RequestType.REQUEST_TYPE_CONTEXT_ONLY,
    priority: float = 0.0,
    sequences: int = 1,
    beams: int = 1,
    streaming: bool = False,
    disagg_request_id: int | None = None,
) -> Request:
    """Create accepted input with native beam and sequence configuration."""
    request_kwargs = {}
    if disagg_request_id is not None:
        request_kwargs["disagg_request_id"] = disagg_request_id
    return Request(
        input_token_ids=[1, 2, 3],
        max_tokens=4,
        client_id=client_id,
        type=request_type,
        priority=priority,
        sampling_config=SamplingConfig(
            beam_width=beams, num_return_sequences=beams if beams > 1 else sequences
        ),
        output_config=OutputConfig(exclude_input_from_output=True),
        streaming=streaming,
        **request_kwargs,
    )


@pytest.fixture
def executor() -> PyExecutor:
    """Keep fetch and response methods real while isolating model and transport work."""
    engine = object.__new__(PyExecutor)
    engine.dist = SimpleNamespace(
        rank=0,
        tp_rank=0,
        tp_size=1,
        world_size=1,
        has_pp=False,
        cp_rank=0,
        cp_size=1,
        cp_config={},
        mapping=SimpleNamespace(tp_group=[0]),
    )
    engine.active_requests = []
    engine.canceled_req_ids = []
    engine.waiting_queue = FCFSWaitingQueue()
    engine._pending_transfer_responses = []
    engine._pending_request_id_releases = []
    engine._cp_ready_request_id_releases = []
    engine._cp_retired_request_ids = {}
    engine._pending_response_terminations = []
    engine._response_channel = ResponseChannel()
    engine.enable_attention_dp = False
    engine.gather_all_responses = False
    engine.kv_connector_manager = None
    engine.kv_cache_transceiver = SimpleNamespace(_fp4_mla_bridge_enabled=False)
    engine.executor_request_queue = ExecutorRequestQueue(
        dist=engine.dist,
        max_batch_size=8,
        enable_iter_perf_stats=True,
        batch_wait_timeout_ms=0,
    )
    engine._kv_load_tracker = SimpleNamespace(enabled=False, begin_step=Mock(return_value=None))
    engine._kv_cache_capacity = 0
    engine.adp_router = SimpleNamespace(exclude_retiring_requests=False)
    engine.control_requests = []
    engine.request_accumulated = []
    engine.is_shutdown = False
    engine._event_loop_error_delivered = threading.Event()
    engine._disable_mpi = False
    engine._has_pending_connector_transfers = Mock(return_value=False)
    engine.hang_detector = SimpleNamespace(pause=nullcontext)
    engine.request_broadcaster = SimpleNamespace(broadcast=lambda requests, **kwargs: requests)
    engine.enable_iter_perf_stats = False
    engine.num_fetch_requests = 0
    engine.should_exclude_last_generation_logits = False
    engine.track_unique_tokens = True
    engine._pop_from_waiting_queue = Mock(return_value=([], {}))
    engine._maybe_record_hang_diagnostic_phase = Mock()
    engine._terminate_request = Mock(side_effect=AssertionError("unactivated request teardown"))
    engine.resource_manager = Mock(spec=["free_resources"])
    engine.sampler = Mock(spec=["release_request"])
    engine._num_embeddings = 1234
    return engine


def _assert_no_resource_cleanup(executor: PyExecutor) -> None:
    """Unactivated requests must not enter active-request resource teardown."""
    assert executor.active_requests == []
    assert executor._pending_response_terminations == []
    executor._terminate_request.assert_not_called()
    executor.resource_manager.free_resources.assert_not_called()
    executor.sampler.release_request.assert_not_called()


def _results(executor: PyExecutor, request_id: int) -> list[LlmResponse]:
    """Read responses already delivered by cancellation, without driving another batch."""
    responses = executor._response_channel.responses[request_id]
    for response in responses:
        assert not response.has_error()
        if isinstance(response.result._result, bytes):
            response.result.deserialize()
    return responses


@pytest.mark.parametrize("queue_type", [FCFSWaitingQueue, PriorityWaitingQueue])
@pytest.mark.parametrize("already_waiting", [False, True])
def test_fetch_completes_queued_context_cancel_without_admission(
    executor: PyExecutor, queue_type: type[WaitingQueue], already_waiting: bool
) -> None:
    """Real fetch must respond even when capacity never admits another request."""
    executor.waiting_queue = queue_type()
    request_id = executor.executor_request_queue.enqueue_request(_request())
    if already_waiting:
        executor._fetch_and_enqueue_requests(executor.waiting_queue, 0)
    executor.executor_request_queue.enqueue_cancel_request(request_id)

    def no_capacity(waiting_queue: WaitingQueue, *_: object) -> tuple[list, dict]:
        """Reject admission after verifying cancellation already left the queue."""
        assert request_id not in {item.id for item in waiting_queue}
        return [], {}

    executor._pop_from_waiting_queue.side_effect = no_capacity
    assert executor._fetch_new_requests(executor.waiting_queue, []) == []

    executor._pop_from_waiting_queue.assert_called_once()
    assert not executor.waiting_queue
    assert executor.canceled_req_ids == []
    assert request_id not in executor.executor_request_queue.start_times
    (response,) = _results(executor, request_id)
    assert response.client_id == 101
    assert response.result.is_final
    assert response.result.finish_reasons == [FinishReason.CANCELLED]
    assert response.result.output_token_ids == [[]]
    assert response.result.context_phase_params is None
    assert executor.num_fetch_requests == 0
    _assert_no_resource_cleanup(executor)


@pytest.mark.parametrize("queue_type", [FCFSWaitingQueue, PriorityWaitingQueue])
def test_duplicate_cancel_preserves_other_waiters_and_cancel_ids(
    executor: PyExecutor, queue_type: type[WaitingQueue]
) -> None:
    executor.waiting_queue = queue_type()
    entries = [
        RequestQueueItem(1, _request(priority=0.1)),
        RequestQueueItem(2, _request(priority=0.9)),
        RequestQueueItem(3, _request(priority=0.5)),
    ]
    executor.waiting_queue.add_requests(entries)
    surviving_order = [item.id for item in executor.waiting_queue if item.id != 2]
    executor.canceled_req_ids = [2, 2, 999]

    executor._cancel_queued_requests(executor.waiting_queue)
    executor.canceled_req_ids.append(2)
    executor._cancel_queued_requests(executor.waiting_queue)

    assert [item.id for item in executor.waiting_queue] == surviving_order
    assert executor.canceled_req_ids == [999, 2]
    assert len(_results(executor, 2)) == 1
    assert len(executor._response_channel.responses[2]) == 1
    _assert_no_resource_cleanup(executor)


@pytest.mark.parametrize("request_type", ALL_REQUEST_TYPES)
@pytest.mark.parametrize(
    "sequences,beams,streaming", [(1, 1, False), (1, 1, True), (3, 1, False), (1, 2, False)]
)
def test_cancel_preserves_native_sequence_and_client_identity(
    executor: PyExecutor, request_type: RequestType, sequences: int, beams: int, streaming: bool
) -> None:
    request_id = executor.executor_request_queue.enqueue_request(
        _request(request_type=request_type, sequences=sequences, beams=beams, streaming=streaming)
    )
    executor.executor_request_queue.enqueue_cancel_request(request_id)
    assert executor._fetch_new_requests(executor.waiting_queue, []) == []

    responses = _results(executor, request_id)
    assert len(responses) == sequences
    assert [response.result.sequence_index for response in responses] == list(range(sequences))
    expected_final = [False] * (sequences - 1) + [True]
    assert [response.result.is_final for response in responses] == expected_final
    for response in responses:
        assert response.request_id == request_id
        assert response.client_id == 101
        assert response.result.finish_reasons == [FinishReason.CANCELLED] * beams
        assert response.result.output_token_ids == [[] for _ in range(beams)]
        assert response.result.context_phase_params is None
    assert executor.executor_request_queue.start_times == {}
    _assert_no_resource_cleanup(executor)


def test_cancel_delivers_all_sequences_before_removing_result_route(executor: PyExecutor) -> None:
    """Drop the raw request's Ray route only after all final responses are sent."""
    route = Mock(spec=["put_response"])
    request_id = executor.enqueue_request(_request(sequences=3), result_wait_queue=route)
    delivered = []

    def record_delivery(client_id: int, response: LlmResponse) -> None:
        """Observe the registered route while each sequence response is enqueued."""
        assert executor._response_channel.result_wait_queues[request_id] is route
        assert client_id == 101
        delivered.append(response)

    route.put_response.remote.side_effect = record_delivery
    executor.executor_request_queue.enqueue_cancel_request(request_id)
    assert executor._fetch_new_requests(executor.waiting_queue, []) == []

    assert len(delivered) == 3
    assert [response.result.is_final for response in delivered] == [False, False, True]
    assert request_id not in executor._response_channel.result_wait_queues
    _assert_no_resource_cleanup(executor)


def test_queued_cancellation_allows_request_id_reuse(executor: PyExecutor) -> None:
    request_id = 1 << 40
    assert (
        executor.executor_request_queue.enqueue_request(
            _request(disagg_request_id=request_id, sequences=2)
        )
        == request_id
    )
    executor.executor_request_queue.enqueue_cancel_request(request_id)
    assert executor._fetch_new_requests(executor.waiting_queue, []) == []

    assert len(_results(executor, request_id)) == 2
    assert (
        executor.executor_request_queue.enqueue_request(_request(disagg_request_id=request_id))
        == request_id
    )
    _assert_no_resource_cleanup(executor)


@pytest.mark.parametrize("cancel_replacement", [False, True], ids=["prior-only", "replacement"])
def test_queued_cancellation_keeps_reused_id_owners_separate(
    executor: PyExecutor, cancel_replacement: bool
) -> None:
    request_id = 1 << 40
    executor._free_request_resources = Mock()
    executor._release_multimodal_resources = Mock()
    assert (
        executor.executor_request_queue.enqueue_request(_request(disagg_request_id=request_id))
        == request_id
    )
    prior_item = executor.executor_request_queue.request_queue.get_nowait()
    prior = executor_request_to_llm_request(
        prior_item.id,
        prior_item.request,
        prior_item.child_req_ids,
        exclude_last_generation_logits=False,
    )
    executor.executor_request_queue.enqueue_cancel_request(request_id)
    prior.finish_by_reason(FinishReason.LENGTH)
    prior_result = prior.create_response()
    assert prior_result is not None
    executor._response_channel.publish([(request_id, prior_result)])
    executor._do_terminate_request(prior)
    (prior_response,) = _results(executor, request_id)
    assert prior_response.result.finish_reasons == [FinishReason.LENGTH]
    assert executor.await_responses(request_id, timeout=datetime.timedelta(0)) == [prior_response]

    assert (
        executor.executor_request_queue.enqueue_request(
            _request(client_id=202, disagg_request_id=request_id)
        )
        == request_id
    )
    if cancel_replacement:
        executor.executor_request_queue.enqueue_cancel_request(request_id)
    assert executor._fetch_new_requests(executor.waiting_queue, []) == []

    if cancel_replacement:
        assert not executor.waiting_queue
        (response,) = _results(executor, request_id)
        assert response.result.finish_reasons == [FinishReason.CANCELLED]
    else:
        (replacement_item,) = list(executor.waiting_queue)
        replacement = executor_request_to_llm_request(
            replacement_item.id,
            replacement_item.request,
            replacement_item.child_req_ids,
            exclude_last_generation_logits=False,
        )
        replacement.finish_by_reason(FinishReason.LENGTH)
        replacement_result = replacement.create_response()
        assert replacement_result is not None
        executor._response_channel.publish([(request_id, replacement_result)])
        executor._do_terminate_request(replacement)
        (response,) = _results(executor, request_id)
        assert response.result.finish_reasons == [FinishReason.LENGTH]
    assert executor.await_responses(request_id, timeout=datetime.timedelta(0)) == [response]
    assert response.client_id == 202
    assert response.result.is_final


def test_worker_abort_does_not_cancel_another_clients_reused_id(executor: PyExecutor) -> None:
    request_id = 1 << 40
    prior_client_id, replacement_client_id = 101, 202
    worker = BaseWorker()
    worker.engine = executor
    try:
        worker._client_id_to_request_id[prior_client_id] = request_id
        executor._free_request_resources = Mock()
        executor._release_multimodal_resources = Mock()
        assert (
            executor.executor_request_queue.enqueue_request(
                _request(client_id=prior_client_id, disagg_request_id=request_id)
            )
            == request_id
        )
        prior_item = executor.executor_request_queue.request_queue.get_nowait()
        prior = executor_request_to_llm_request(
            prior_item.id,
            prior_item.request,
            prior_item.child_req_ids,
            exclude_last_generation_logits=False,
        )
        prior.finish_by_reason(FinishReason.LENGTH)
        prior_response = prior.create_response()
        assert prior_response is not None
        executor._response_channel.publish([(request_id, prior_response)])
        executor._do_terminate_request(prior)
        assert worker._client_id_to_request_id[prior_client_id] == request_id

        assert (
            executor.executor_request_queue.enqueue_request(
                _request(client_id=replacement_client_id, disagg_request_id=request_id)
            )
            == request_id
        )
        worker._client_id_to_request_id[replacement_client_id] = request_id
        worker.abort_request(prior_client_id)
        assert executor._fetch_new_requests(executor.waiting_queue, []) == []
        assert [item.id for item in executor.waiting_queue] == [request_id]
        assert executor.executor_request_queue._inflight_request_ids == {request_id}

        worker.abort_request(replacement_client_id)
        assert executor._fetch_new_requests(executor.waiting_queue, []) == []
        assert not executor.waiting_queue
        assert _results(executor, request_id)[-1].result.finish_reasons == [FinishReason.CANCELLED]
    finally:
        worker.engine = None


def test_request_id_reuse_waits_for_all_sequences(executor: PyExecutor) -> None:
    request_id = 1 << 40
    executor._free_request_resources = Mock()
    executor._release_multimodal_resources = Mock()
    assert (
        executor.executor_request_queue.enqueue_request(
            _request(disagg_request_id=request_id, sequences=2)
        )
        == request_id
    )
    item = executor.executor_request_queue.request_queue.get_nowait()
    request = executor_request_to_llm_request(
        item.id, item.request, item.child_req_ids, exclude_last_generation_logits=False
    )

    executor._do_terminate_request(request)
    with pytest.raises(ValueError, match="already in use"):
        executor.executor_request_queue.enqueue_request(_request(disagg_request_id=request_id))

    executor._do_terminate_request(request.child_requests[0])
    assert (
        executor.executor_request_queue.enqueue_request(_request(disagg_request_id=request_id))
        == request_id
    )


def test_response_route_is_removed_before_request_id_reuse(executor: PyExecutor) -> None:
    request_id = 1 << 40
    executor._free_request_resources = Mock()
    executor._release_multimodal_resources = Mock()
    executor.executor_request_queue.enqueue_request(_request(disagg_request_id=request_id))
    item = executor.executor_request_queue.request_queue.get_nowait()
    request = executor_request_to_llm_request(
        item.id, item.request, item.child_req_ids, exclude_last_generation_logits=False
    )
    route = Mock()
    executor._response_channel.register([request_id], route)
    release_route = executor._response_channel.release

    def check_release_order(finished_id: int) -> None:
        assert finished_id in executor.executor_request_queue._inflight_request_ids
        release_route(finished_id)

    executor._response_channel.release = check_release_order
    executor._do_terminate_request(request)
    assert request_id not in executor._response_channel.result_wait_queues

    executor.executor_request_queue.enqueue_request(_request(disagg_request_id=request_id))
    new_route = Mock()
    executor._response_channel.register([request_id], new_route)
    assert executor._response_channel.result_wait_queues[request_id] is new_route
    executor._do_terminate_request(request)
    assert executor._response_channel.result_wait_queues[request_id] is new_route
    with pytest.raises(ValueError, match="already in use"):
        executor.executor_request_queue.enqueue_request(_request(disagg_request_id=request_id))


def test_late_termination_does_not_displace_reused_id(executor: PyExecutor) -> None:
    request_id = 1 << 40
    executor._terminate_request = PyExecutor._terminate_request.__get__(executor)
    executor._free_request_resources = Mock()
    executor._pending_recompute_pause_ids = set()
    executor._disagg_coordinator = Mock()
    executor._disagg_coordinator.defer_gen_termination.return_value = False
    executor.kv_connector_manager = Mock()
    executor.kv_connector_manager.defer_load_termination.return_value = False
    handler = DisaggPPTerminationHandler(executor.dist, executor._on_disagg_pp_termination)
    executor._disagg_pp_termination_handler = handler

    def new_request() -> LlmRequest:
        assert (
            executor.executor_request_queue.enqueue_request(_request(disagg_request_id=request_id))
            == request_id
        )
        item = executor.executor_request_queue.request_queue.get_nowait()
        return executor_request_to_llm_request(
            item.id, item.request, item.child_req_ids, exclude_last_generation_logits=False
        )

    retired = new_request()
    executor._response_channel.register([request_id], Mock())
    executor._terminate_request(retired)
    assert handler._pending_termination[request_id] is retired
    handler._terminator_func(handler._pending_termination.pop(request_id))
    assert retired.py_request_id_release_notified

    current = new_request()
    current_route = Mock()
    executor._response_channel.register([request_id], current_route)
    executor._terminate_request(current)
    assert handler._pending_termination[request_id] is current

    executor._disagg_coordinator.reset_mock()
    executor.kv_connector_manager.reset_mock()
    retired.py_mm_encoder_event = Mock()
    retired.py_encoder_output = object()
    executor._terminate_request(retired)
    assert handler._pending_termination[request_id] is current
    assert retired.py_mm_encoder_event is None
    assert retired.py_encoder_output is None
    assert executor._response_channel.result_wait_queues[request_id] is current_route
    executor._disagg_coordinator.defer_gen_termination.assert_not_called()
    executor.kv_connector_manager.release_unstarted_prefix_loads.assert_not_called()
    executor.kv_connector_manager.defer_load_termination.assert_not_called()
    executor._free_request_resources.assert_called_once_with(retired)
    with pytest.raises(ValueError, match="already in use"):
        executor.executor_request_queue.enqueue_request(_request(disagg_request_id=request_id))

    handler._terminator_func(handler._pending_termination.pop(request_id))
    assert current.py_request_id_release_notified
    assert executor._response_channel.result_wait_queues.get(request_id) is None
    assert (
        executor.executor_request_queue.enqueue_request(_request(disagg_request_id=request_id))
        == request_id
    )


def test_peer_retirement_reaches_admitting_rank_before_idle(
    executor: PyExecutor,
) -> None:
    request_id = 1 << 40
    executor.executor_request_queue.enqueue_request(_request(disagg_request_id=request_id))
    item = executor.executor_request_queue.request_queue.get_nowait()
    request = executor_request_to_llm_request(
        item.id, item.request, item.child_req_ids, exclude_last_generation_logits=False
    )
    executor.enable_attention_dp = True
    executor.dist.world_size = 2
    executor.dist.mapping = SimpleNamespace(tp_group=[0, 1], pp_rank=0, cp_rank=0)
    executor._stage_responses = False
    executor._pending_request_id_releases = []
    route = Mock()
    executor._response_channel.register([request_id], route)
    executor.dist.tp_gather = lambda responses: [responses, peer_payload]
    peer_payload = []

    peer = object.__new__(PyExecutor)
    peer.enable_attention_dp = True
    peer.gather_all_responses = False
    peer.dist = SimpleNamespace(rank=1, world_size=2, cp_size=1, mapping=executor.dist.mapping)
    peer.dist.tp_gather = lambda responses: peer_payload.extend(responses)
    peer._pending_request_id_releases = []
    peer._free_request_resources = Mock()
    peer._release_multimodal_resources = Mock()
    peer._maybe_record_hang_diagnostic_phase = Mock()
    peer.peer_response_packer = pack_final_responses

    peer._do_terminate_request(request)
    assert len(peer._pending_request_id_releases) == 1
    assert request_id in executor.executor_request_queue._inflight_request_ids

    get_requests = Mock(return_value=[])
    executor.executor_request_queue.get_from_request_queue = get_requests
    executor.executor_request_queue.batch_wait_timeout_ms = 250
    executor._fetch_and_enqueue_requests(
        executor.waiting_queue, 0, pending_request_id_releases=True
    )
    assert get_requests.call_args.args[0] == datetime.timedelta(0)
    assert get_requests.call_args.kwargs["wait_for_batch"] is False

    packed_result = SimpleNamespace(
        is_final=True,
        ends_after_context=True,
        return_perf_metrics=False,
        context_logits=None,
        context_prompt_logprob_rows=None,
    )
    packed_response = SimpleNamespace(result=packed_result, client_id=101)
    peer._gather_and_publish_responses(
        [
            (request_id, LlmResponse(request_id=request_id, client_id=101)),
            (request_id + 1, packed_response),
        ]
    )
    assert isinstance(peer_payload[-2][1], PackedResponses)
    assert peer_payload[-1][0] == request_id
    assert peer_payload[-1][1].parent_request_id is None
    executor._gather_and_publish_responses([])
    route.put_response.remote.assert_called_once()
    assert peer._pending_request_id_releases == []
    assert request_id not in executor.executor_request_queue._inflight_request_ids
    assert request_id not in executor._response_channel.result_wait_queues
    assert (
        executor.executor_request_queue.enqueue_request(_request(disagg_request_id=request_id))
        == request_id
    )

    padding = LlmRequest(
        request_id=ATTENTION_DP_DUMMY_REQUEST_ID,
        max_new_tokens=1,
        input_tokens=[1],
        sampling_config=SamplingConfig(),
        is_streaming=False,
    )
    padding.is_attention_dp_dummy = True
    peer._do_terminate_request(padding)
    assert peer._pending_request_id_releases == []


def test_retirement_does_not_skip_batch_wait_with_live_requests(
    executor: PyExecutor,
) -> None:
    executor.executor_request_queue.batch_wait_timeout_ms = 250
    get_requests = Mock(return_value=[])
    executor.executor_request_queue.get_from_request_queue = get_requests

    executor._fetch_and_enqueue_requests(
        executor.waiting_queue, 1, pending_request_id_releases=True
    )

    assert get_requests.call_args.args[0] == datetime.timedelta(0)
    assert get_requests.call_args.kwargs["wait_for_batch"] is True


@pytest.mark.parametrize("gather_all", [False, True])
def test_cp_replicas_retire_before_admitting_id_reuse(
    executor: PyExecutor, gather_all: bool
) -> None:
    request_id = 1 << 40
    executor.executor_request_queue.enqueue_request(_request(disagg_request_id=request_id))
    item = executor.executor_request_queue.request_queue.get_nowait()
    route = Mock()
    executor._response_channel.register([request_id], route)
    executor.enable_attention_dp = True
    executor.gather_all_responses = gather_all
    executor.dist.world_size = 2
    executor.dist.cp_size = 2
    executor.dist.mapping = SimpleNamespace(tp_group=[0], pp_rank=0, cp_rank=0)
    executor.adp_router = DefaultADPRouter(executor.dist)
    executor._stage_responses = False
    executor._free_request_resources = Mock()
    executor._release_multimodal_resources = Mock()
    executor.dist.tp_gather = lambda responses: [responses]
    sent_responses = {}

    def allgather_responses(responses):
        sent_responses["root"] = responses
        return [responses, []]

    executor.dist.allgather = allgather_responses

    other = object.__new__(PyExecutor)
    other.dist = SimpleNamespace(
        rank=1,
        tp_rank=0,
        cp_size=2,
        world_size=2,
        mapping=SimpleNamespace(tp_group=[1], pp_rank=0, cp_rank=1),
    )
    other.enable_attention_dp = True
    other.gather_all_responses = gather_all
    other._response_channel = ResponseChannel()
    other._response_channel.register([request_id], Mock())
    other._stage_responses = False
    other._maybe_record_hang_diagnostic_phase = Mock()
    other.dist.allgather = lambda responses: [sent_responses["root"], responses]
    other._pending_request_id_releases = []
    other._cp_ready_request_id_releases = []
    other._cp_retired_request_ids = {}
    other.adp_router = DefaultADPRouter(other.dist)
    other._free_request_resources = Mock()
    other._release_multimodal_resources = Mock()

    first = executor_request_to_llm_request(
        item.id, item.request, item.child_req_ids, exclude_last_generation_logits=False
    )
    second = executor_request_to_llm_request(
        item.id, item.request, item.child_req_ids, exclude_last_generation_logits=False
    )
    executor._do_terminate_request(first)
    with pytest.raises(ValueError, match="already in use"):
        executor.executor_request_queue.enqueue_request(_request(disagg_request_id=request_id))

    first_exchange = Mock(return_value=[[(request_id, None)], []])
    executor.dist.cp_allgather = first_exchange
    other.dist.cp_allgather = first_exchange
    executor.adp_router._cp_request_id_releases = None
    other.adp_router._cp_request_id_releases = None
    executor._exchange_cp_request_id_releases()
    other._exchange_cp_request_id_releases()
    executor._gather_and_publish_responses([])
    if gather_all:
        other._gather_and_publish_responses([])
    assert request_id in executor._response_channel.result_wait_queues
    with pytest.raises(ValueError, match="already in use"):
        executor.executor_request_queue.enqueue_request(_request(disagg_request_id=request_id))

    other._do_terminate_request(second)
    second_exchange = Mock(return_value=[[], [(request_id, None)]])
    executor.dist.cp_allgather = second_exchange
    other.dist.cp_allgather = second_exchange
    executor.adp_router._cp_request_id_releases = None
    other.adp_router._cp_request_id_releases = None
    executor._exchange_cp_request_id_releases()
    other._exchange_cp_request_id_releases()
    executor._gather_and_publish_responses([])
    if gather_all:
        other._gather_and_publish_responses([])
        assert request_id not in other._response_channel.result_wait_queues
    assert request_id not in executor._response_channel.result_wait_queues
    assert (
        executor.executor_request_queue.enqueue_request(_request(disagg_request_id=request_id))
        == request_id
    )

    reused = executor.executor_request_queue.request_queue.get_nowait()
    executor._response_channel.register([request_id], Mock())
    other._response_channel.register([request_id], Mock())
    next_first = executor_request_to_llm_request(
        reused.id, reused.request, reused.child_req_ids, exclude_last_generation_logits=False
    )
    next_second = executor_request_to_llm_request(
        reused.id, reused.request, reused.child_req_ids, exclude_last_generation_logits=False
    )
    other._do_terminate_request(second)
    other._free_request_resources.assert_called_once_with(second)
    executor._do_terminate_request(next_first)
    next_exchange = Mock(
        return_value=[
            tuple(executor._pending_request_id_releases),
            tuple(other._pending_request_id_releases),
        ]
    )
    executor.dist.cp_allgather = next_exchange
    other.dist.cp_allgather = next_exchange
    executor.adp_router._cp_request_id_releases = None
    other.adp_router._cp_request_id_releases = None
    executor._exchange_cp_request_id_releases()
    other._exchange_cp_request_id_releases()
    executor._gather_and_publish_responses([])
    if gather_all:
        other._gather_and_publish_responses([])
    assert request_id in executor._response_channel.result_wait_queues
    with pytest.raises(ValueError, match="already in use"):
        executor.executor_request_queue.enqueue_request(_request(disagg_request_id=request_id))

    other._do_terminate_request(next_second)
    last_exchange = Mock(return_value=[[], tuple(other._pending_request_id_releases)])
    executor.dist.cp_allgather = last_exchange
    other.dist.cp_allgather = last_exchange
    executor.adp_router._cp_request_id_releases = None
    other.adp_router._cp_request_id_releases = None
    executor._exchange_cp_request_id_releases()
    other._exchange_cp_request_id_releases()
    executor._gather_and_publish_responses([])
    if gather_all:
        other._gather_and_publish_responses([])
        assert request_id not in other._response_channel.result_wait_queues
    assert request_id not in executor._response_channel.result_wait_queues
    assert (
        executor.executor_request_queue.enqueue_request(_request(disagg_request_id=request_id))
        == request_id
    )


def test_cp_inline_retirement_releases_id_only_after_both_owners_report(
    executor: PyExecutor,
) -> None:
    request_id = 1 << 40
    executor.executor_request_queue.enqueue_request(_request(disagg_request_id=request_id))
    item = executor.executor_request_queue.request_queue.get_nowait()
    request = executor_request_to_llm_request(
        item.id, item.request, item.child_req_ids, exclude_last_generation_logits=False
    )
    executor.enable_attention_dp = True
    executor.gather_all_responses = False
    executor.dist.cp_size = 2
    executor.dist.world_size = 2
    executor.dist.tp_rank = 0
    executor.dist.has_cp_helix = True
    executor.dist.mapping = SimpleNamespace(tp_group=[0], pp_rank=0, cp_rank=0)

    other = object.__new__(PyExecutor)
    other.dist = SimpleNamespace(rank=1, cp_size=2, mapping=SimpleNamespace(pp_rank=0, cp_rank=1))
    other.enable_attention_dp = True
    other.gather_all_responses = False
    other._pending_request_id_releases = []
    other._free_request_resources = Mock()
    other._release_multimodal_resources = Mock()
    other._response_channel = ResponseChannel()
    other_request = executor_request_to_llm_request(
        item.id, item.request, item.child_req_ids, exclude_last_generation_logits=False
    )

    inline_rounds = []

    def gather_inline_releases(row):
        inline_rounds.append((row[3], len(other._pending_request_id_releases)))
        other_row = np.zeros_like(row)
        other_row[5::2] = -1
        other_row[2:4] = len(other._pending_request_id_releases)
        if other._pending_request_id_releases:
            other_row[4] = other._pending_request_id_releases[0][0]
        return np.asarray([row, other_row])

    executor.dist.cp_allgather_int64 = gather_inline_releases
    executor.dist.tp_allgather_int64 = lambda row: np.asarray([row])
    executor.dist.tp_gather = lambda responses: [responses]
    executor.dist.cp_allgather = Mock(side_effect=AssertionError("object gather is unnecessary"))
    executor.adp_router = DefaultADPRouter(executor.dist)
    executor._stage_responses = False
    executor._free_request_resources = Mock()
    executor._release_multimodal_resources = Mock()
    executor._response_channel.register([request_id], Mock())

    executor._do_terminate_request(request)
    with pytest.raises(ValueError, match="already in use"):
        executor.executor_request_queue.enqueue_request(_request(disagg_request_id=request_id))

    executor.adp_router.gather_all_rank_states(
        [],
        num_pending_request_id_releases=1,
        local_request_id_releases=tuple(executor._pending_request_id_releases),
    )
    executor._exchange_cp_request_id_releases()
    executor._gather_and_publish_responses([])

    assert executor._cp_retired_request_ids == {(request_id, None): {0}}
    assert request_id in executor._response_channel.result_wait_queues
    with pytest.raises(ValueError, match="already in use"):
        executor.executor_request_queue.enqueue_request(_request(disagg_request_id=request_id))

    other._do_terminate_request(other_request)
    assert other._pending_request_id_releases == [(request_id, None)]
    executor.adp_router.gather_all_rank_states(
        [],
        num_pending_request_id_releases=0,
        local_request_id_releases=tuple(executor._pending_request_id_releases),
    )
    executor._exchange_cp_request_id_releases()
    executor._gather_and_publish_responses([])

    assert inline_rounds == [(1, 0), (0, 1)]
    assert executor.dist.cp_allgather.call_count == 0
    assert executor._pending_request_id_releases == []
    assert executor._cp_retired_request_ids == {}
    assert request_id not in executor._response_channel.result_wait_queues
    assert (
        executor.executor_request_queue.enqueue_request(_request(disagg_request_id=request_id))
        == request_id
    )


def test_cancel_uses_request_id_when_client_id_is_absent(executor: PyExecutor) -> None:
    executor.waiting_queue.add_request(RequestQueueItem(7, _request(client_id=None)))
    executor.canceled_req_ids = [7]
    executor._cancel_queued_requests(executor.waiting_queue)
    (response,) = _results(executor, 7)
    assert response.client_id == response.request_id == 7


def test_activation_winner_stays_on_existing_cancel_path(executor: PyExecutor) -> None:
    entry = RequestQueueItem(1, _request())
    executor.waiting_queue.add_request(entry)
    activated = executor.waiting_queue.pop_request()
    active = executor_request_to_llm_request(
        activated.id, activated.request, child_req_ids=[], exclude_last_generation_logits=False
    )
    executor.active_requests = [active]
    executor.canceled_req_ids = [1]
    executor._cancel_queued_requests(executor.waiting_queue)
    assert executor.active_requests == [active]
    assert not active.is_finished
    assert executor.canceled_req_ids == [1]
    assert executor._pending_transfer_responses == []
    executor._terminate_request.assert_not_called()


def test_completed_result_is_not_replaced_when_queue_entry_is_absent(executor: PyExecutor) -> None:
    original = LlmResponse(request_id=1, client_id=101, error_msg="prior failure")
    executor._pending_transfer_responses = [(1, original)]
    executor.canceled_req_ids = [1]
    executor._cancel_queued_requests(executor.waiting_queue)
    assert executor._pending_transfer_responses == [(1, original)]
    assert executor.canceled_req_ids == [1]
    _assert_no_resource_cleanup(executor)


def test_queued_result_does_not_flush_unrelated_retirement(executor: PyExecutor) -> None:
    original = LlmResponse(request_id=2, client_id=202, error_msg="earlier transfer failure")
    retained = object()
    executor._pending_transfer_responses = [(2, original)]
    executor._pending_response_terminations = [retained]
    executor.waiting_queue.add_request(RequestQueueItem(1, _request()))
    executor.canceled_req_ids = [1]

    executor._cancel_queued_requests(executor.waiting_queue)

    assert len(_results(executor, 1)) == 1
    assert 2 not in executor._response_channel.responses
    assert executor._pending_transfer_responses == [(2, original)]
    assert executor._pending_response_terminations == [retained]
    executor._terminate_request.assert_not_called()


@pytest.mark.parametrize("connector", [False, True])
def test_every_queued_request_type_is_answered(executor: PyExecutor, connector: bool) -> None:
    """No queued entry leaves the queue on cancellation without a terminal response."""
    entries = [
        RequestQueueItem(i, _request(request_type=t)) for i, t in enumerate(ALL_REQUEST_TYPES, 1)
    ]
    executor.waiting_queue.add_requests(entries)
    executor.canceled_req_ids = [entry.id for entry in entries]
    # Connectors first see a request at allocation, so a queued entry has no connector state.
    executor.kv_connector_manager = object() if connector else None
    executor._cancel_queued_requests(executor.waiting_queue)
    assert not executor.waiting_queue
    assert executor.canceled_req_ids == []
    for entry in entries:
        (response,) = _results(executor, entry.id)
        assert response.result is not None
        assert response.result.is_final
        assert response.result.finish_reasons == [FinishReason.CANCELLED]
    _assert_no_resource_cleanup(executor)


def test_cancel_keeps_queued_arrival_time(executor: PyExecutor) -> None:
    """Perf metrics of a queued cancellation report the request's arrival, not the cancel."""
    request = _request(request_type=RequestType.REQUEST_TYPE_CONTEXT_AND_GENERATION, sequences=2)
    request.output_config = OutputConfig(exclude_input_from_output=True, return_perf_metrics=True)
    request_id = executor.executor_request_queue.enqueue_request(
        ExecutorRequest(request, PythonRequestInputs(arrival_time=123.0))
    )
    executor.executor_request_queue.enqueue_cancel_request(request_id)
    assert executor._fetch_new_requests(executor.waiting_queue, []) == []
    responses = _results(executor, request_id)
    assert len(responses) == 2
    for response in responses:
        assert response.result is not None
        metrics = response.result.request_perf_metrics
        assert metrics.timing_metrics.arrival_time == datetime.timedelta(seconds=123)


@pytest.mark.parametrize(
    "adp,gather_all,rank,produces_response",
    [
        (False, False, 0, True),
        (False, False, 1, False),
        (False, True, 1, True),
        (True, False, 0, True),
        (True, False, 1, False),
        (True, True, 0, True),
        (True, True, 1, False),
    ],
)
def test_replicated_queue_cancellation_preserves_response_collective(
    executor: PyExecutor, adp: bool, gather_all: bool, rank: int, produces_response: bool
) -> None:
    executor.enable_attention_dp = adp
    executor.gather_all_responses = gather_all
    executor.dist.rank = executor.dist.tp_rank = rank
    executor.dist.tp_size = executor.dist.world_size = 2
    executor.dist.mapping.tp_group = [0, 1]
    executor.dist.tp_gather = Mock(side_effect=lambda responses: [responses, []])
    executor.dist.allgather = Mock(side_effect=lambda responses: [responses, []])
    executor._enqueue_responses = Mock(wraps=executor._enqueue_responses)
    executor.waiting_queue.add_request(RequestQueueItem(1, _request()))
    executor.canceled_req_ids = [1]

    executor._cancel_queued_requests(executor.waiting_queue)

    assert not executor.waiting_queue
    assert executor.canceled_req_ids == []
    assert executor._pending_transfer_responses == []
    executor._enqueue_responses.assert_called_once()
    assert len(executor._enqueue_responses.call_args.args[0]) == int(produces_response)
    if adp:
        collective = executor.dist.allgather if gather_all else executor.dist.tp_gather
        collective.assert_called_once()
        assert len(collective.call_args.args[0]) == int(produces_response)
    else:
        executor.dist.tp_gather.assert_not_called()
        executor.dist.allgather.assert_not_called()
    _assert_no_resource_cleanup(executor)
