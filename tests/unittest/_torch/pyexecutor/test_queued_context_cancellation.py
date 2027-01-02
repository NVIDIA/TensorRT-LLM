# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Complete never-activated cancellation through native request/result objects.

The queue, fetch path and response handling are real. Admission, rank transport
and model/resource work are controlled boundaries; these CPU tests do not
qualify in-flight transfer cancellation or GPU/NIXL retirement.
"""

import datetime
import threading
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from queue import Empty
from types import MethodType, SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
from _torch.disaggregation.fake_dist import FakeDistGroup

from tensorrt_llm._torch.disaggregation.orchestration.pp_termination import (
    DisaggPPTerminationHandler,
)
from tensorrt_llm._torch.disaggregation.orchestration.transfer_manager import AsyncTransferManager
from tensorrt_llm._torch.pyexecutor.executor_request_queue import (
    CONTROL_REQUEST_ID,
    REQUEST_ID_RETIREMENT_VOTE_REQUEST_ID,
    ExecutorRequestQueue,
    RequestQueueItem,
)
from tensorrt_llm._torch.pyexecutor.llm_request import (
    ATTENTION_DP_DUMMY_REQUEST_ID,
    LlmRequest,
    LlmResponse,
    executor_request_to_llm_request,
)
from tensorrt_llm._torch.pyexecutor.py_executor import BatchStatePP, PyExecutor
from tensorrt_llm._torch.pyexecutor.request_delivery import ResponseChannel
from tensorrt_llm._torch.pyexecutor.request_inputs import ExecutorRequest, PythonRequestInputs
from tensorrt_llm._torch.pyexecutor.request_utils import RequestBroadcaster
from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManagerType
from tensorrt_llm._torch.pyexecutor.scheduler import (
    FCFSWaitingQueue,
    ScheduledRequests,
    WaitingQueue,
)
from tensorrt_llm._torch.pyexecutor.scheduler.adp_router import DefaultADPRouter
from tensorrt_llm._torch.pyexecutor.scheduler.gen_admission_queue import (
    GenAdmissionConfig,
    GenAdmissionWaitingQueue,
)
from tensorrt_llm._torch.pyexecutor.scheduler.rank_state import RankState
from tensorrt_llm._torch.pyexecutor.scheduler.waiting_queue import (
    AgingPriorityWaitingQueue,
    PriorityWaitingQueue,
)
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


def _make_executor() -> PyExecutor:
    """Keep fetch and response methods real while isolating model and transport work."""
    engine = object.__new__(PyExecutor)
    engine.dist = SimpleNamespace(
        rank=0,
        tp_rank=0,
        tp_size=1,
        pp_size=1,
        world_size=1,
        has_pp=False,
        cp_rank=0,
        cp_size=1,
        cp_config={},
        has_cp_helix=False,
        mapping=SimpleNamespace(tp_group=[0]),
    )
    engine.max_beam_width = 1
    engine.active_requests = []
    engine.canceled_req_ids = []
    engine.waiting_queue = FCFSWaitingQueue()
    engine._pending_transfer_responses = []
    engine._pending_request_id_releases = []
    engine._pending_pp_request_id_releases = []
    engine._pp_retired_request_ids = {}
    engine._cp_ready_request_id_releases = []
    engine._cp_retired_request_ids = {}
    engine._overlap_request_id_holds = {}
    engine._overlap_deferred_request_id_releases = {}
    engine._pending_response_terminations = []
    engine._response_channel = ResponseChannel()
    engine._staged_responses = []
    engine._staged_request_id_releases = []
    engine.enable_attention_dp = False
    engine.gather_all_responses = False
    engine.max_num_active_requests = 8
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

    def no_admissions(_waiting_queue, _active_count, rank_states):
        routing = (
            SimpleNamespace(
                rank_states=rank_states,
                rank_cap=engine.max_num_active_requests,
                placement={},
            )
            if engine.enable_attention_dp
            else None
        )
        return [], routing

    engine._pop_from_waiting_queue = Mock(side_effect=no_admissions)
    engine._maybe_record_hang_diagnostic_phase = Mock()
    engine._terminate_request = Mock(side_effect=AssertionError("unactivated request teardown"))
    engine.resource_manager = Mock(spec=["free_resources"])
    engine.sampler = Mock(spec=["release_request"])
    engine._num_embeddings = 1234
    return engine


def _checked_broadcast(
    group: FakeDistGroup, rank: int, requests: list[RequestQueueItem]
) -> list[RequestQueueItem]:
    return group.rank(rank)._gather(group.world_rendezvous(), "broadcast", requests)[0]


def _checked_tp_fetch_pair(
    root: PyExecutor, peer: PyExecutor
) -> tuple[FakeDistGroup, Callable[[int], list[LlmRequest]]]:
    group = FakeDistGroup(2, 2)
    for rank, engine in enumerate((root, peer)):
        engine.dist.rank = engine.dist.tp_rank = rank
        engine.dist.tp_size = engine.dist.world_size = 2
        engine.dist.mapping = SimpleNamespace(tp_group=[0, 1], pp_rank=0, cp_rank=0)
        engine.dist.allgather = lambda releases, rank=rank: group.rank(rank)._gather(
            group.world_rendezvous(), "allgather", releases
        )
        engine.request_broadcaster = Mock()
        engine.request_broadcaster.broadcast.side_effect = (
            lambda requests, rank=rank, **_kwargs: _checked_broadcast(group, rank, requests)
        )
        engine.executor_request_queue.get_from_request_queue = Mock(return_value=[])

    def fetch(rank: int) -> list[LlmRequest]:
        engine = (root, peer)[rank]
        return engine._fetch_new_requests(engine.waiting_queue, [])

    return group, fetch


def _transfer_manager(request: LlmRequest | None = None) -> AsyncTransferManager:
    manager = AsyncTransferManager(
        SimpleNamespace(resource_managers={ResourceManagerType.KV_CACHE_MANAGER: Mock()}),
        should_store_blocks=False,
    )
    if request is not None:
        manager.start_transfer(request)
    return manager


@pytest.fixture
def executor() -> PyExecutor:
    return _make_executor()


def _pp_completed_batch(engine: PyExecutor, request: LlmRequest) -> BatchStatePP:
    batch = ScheduledRequests()
    batch.append_context_request(request)
    engine._hold_overlap_request_ids(batch)
    engine._is_kv_manager_v2 = False
    engine.speculation_gate = None
    engine.kv_cache_transceiver = None
    engine._disagg_coordinator = Mock()
    engine._disagg_pp_termination_handler = None
    engine.model_engine = SimpleNamespace(attn_metadata=None, kv_cache_dtype_byte_size=None)
    engine._update_requests = Mock()
    engine._flush_pending_transfer_responses = Mock()
    engine._handle_capturable_guided_decoder_errors = Mock()
    engine._handle_canceled_requests = Mock()
    engine._remove_inflight_ids = Mock()
    engine._commit_kv_cache_stats = Mock()
    engine._flush_iter_stats_synced = Mock()
    engine._free_request_resources = Mock()
    engine._release_multimodal_resources = Mock()
    engine.resource_manager = Mock()

    def finish_request(*, handled_inflight_ids: list[int] | None = None) -> list:
        engine._do_terminate_request(request)
        return []

    engine._handle_responses = finish_request
    return BatchStatePP(scheduled_requests=batch, sample_state=None)


def _aging_queue() -> AgingPriorityWaitingQueue:
    queue = AgingPriorityWaitingQueue(max_wait_s=60.0)
    queue.set_now(0.0)
    return queue


def _record_container_walks(owner: object, walks: list[str]) -> None:
    """Replace ``owner``'s containers with copies that record each walk."""
    for name, value in list(vars(owner).items()):
        kind = type(value)
        if kind not in (list, set, dict, deque):
            continue
        walk_methods = ("__iter__", "keys", "values", "items") if kind is dict else ("__iter__",)

        def recorder(method: Callable, name: str = name) -> Callable:
            def walk(self: object, *args: object) -> object:
                walks.append(name)
                return method(self, *args)

            return walk

        counted = type(
            f"Walked{kind.__name__}", (kind,), {m: recorder(getattr(kind, m)) for m in walk_methods}
        )
        setattr(owner, name, counted(value))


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
        assert not executor.executor_request_queue.has_dispatched_request_ids()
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
    (item,) = executor.executor_request_queue.get_from_request_queue(
        datetime.timedelta(0), wait_for_batch=False
    )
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
    executor.kv_connector_manager.has_pending_load.return_value = False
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
    retired.py_mm_encoder_event = Mock()
    retired.py_encoder_output = object()
    executor._response_channel.register([request_id], Mock())
    executor._terminate_request(retired)
    assert handler._pending_termination[request_id] is retired
    handler._terminator_func(handler._pending_termination.pop(request_id))
    assert retired.py_request_id_release_notified
    assert retired.py_mm_encoder_event is None
    assert retired.py_encoder_output is None

    current = new_request()
    current_route = Mock()
    executor._response_channel.register([request_id], current_route)
    executor._terminate_request(current)
    assert handler._pending_termination[request_id] is current

    executor._disagg_coordinator.reset_mock()
    executor.kv_connector_manager.reset_mock()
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


@pytest.mark.parametrize("group_hold", [False, True], ids=["immediate", "overlap"])
def test_peer_retirement_reaches_admitting_rank_before_idle(
    executor: PyExecutor,
    group_hold: bool,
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
    peer.dist = SimpleNamespace(
        rank=1, world_size=2, cp_size=1, pp_size=1, mapping=executor.dist.mapping
    )
    peer.dist.tp_gather = lambda responses: peer_payload.extend(responses)
    peer._pending_transfer_responses = []
    peer._pending_request_id_releases = []
    peer._overlap_request_id_holds = {}
    peer._overlap_deferred_request_id_releases = {}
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
        executor.executor_request_queue.enqueue_request(
            _request(disagg_request_id=request_id, client_id=None, sequences=2)
        )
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

    executor._response_channel.await_any(0, is_shutdown=lambda: False)
    group_item = executor.executor_request_queue.request_queue.get_nowait()
    parent = executor_request_to_llm_request(
        group_item.id, group_item.request, group_item.child_req_ids, False
    )
    (child,) = parent.child_requests
    assert parent.py_client_id == request_id
    parent.py_sequence_group.error_sent = True
    for sequence in (child, parent):
        sequence.finish_by_reason(FinishReason.CANCELLED)
    group_route = Mock()
    executor._response_channel.register([request_id], group_route)
    group_batch = SimpleNamespace(all_requests=lambda: [parent])
    if group_hold:
        peer._hold_overlap_request_ids(group_batch)
    peer._do_terminate_request(child)
    peer._do_terminate_request(parent)
    peer_payload.clear()
    peer.peer_response_packer = None
    error = LlmResponse(
        request_id=request_id,
        client_id=request_id,
        error_msg="group failed",
        ends_sequence_group=True,
    )
    peer._gather_and_publish_responses([(request_id, error)])
    executor._gather_and_publish_responses([])
    assert executor._response_channel.await_any(0, is_shutdown=lambda: False) == [error]
    group_route.put_response.remote.assert_called_once_with(request_id, error)
    if group_hold:
        with pytest.raises(ValueError, match="already in use"):
            executor.executor_request_queue.enqueue_request(_request(disagg_request_id=request_id))
        peer._release_overlap_request_id_holds(group_batch)
        peer_payload.clear()
        peer._gather_and_publish_responses([])
        executor._gather_and_publish_responses([])
    assert request_id not in executor.executor_request_queue._inflight_request_ids

    replacement_route = Mock()
    assert (
        executor.executor_request_queue.enqueue_request(
            _request(disagg_request_id=request_id, client_id=None)
        )
        == request_id
    )
    replacement_item = executor.executor_request_queue.request_queue.get_nowait()
    replacement = executor_request_to_llm_request(
        replacement_item.id, replacement_item.request, replacement_item.child_req_ids, False
    )
    assert replacement.py_client_id == request_id
    executor._response_channel.register([request_id], replacement_route)
    response = LlmResponse(request_id=request_id, client_id=replacement.py_client_id)
    peer_payload.clear()
    peer._gather_and_publish_responses([(request_id, response)])
    executor._gather_and_publish_responses([])
    assert executor._response_channel.await_any(0, is_shutdown=lambda: False) == [response]
    replacement_route.put_response.remote.assert_called_once_with(request_id, response)


@pytest.mark.parametrize("stage_responses", [False, True], ids=["immediate", "staged"])
def test_accepted_group_reuse_reaches_both_publishing_ranks(
    executor: PyExecutor, stage_responses: bool
) -> None:
    """An admitted replacement follows its prior group error on each publishing rank."""
    request_id = 1 << 40
    peer = _make_executor()
    engines = (executor, peer)
    root_get_requests = executor.executor_request_queue.get_from_request_queue
    group, _ = _checked_tp_fetch_pair(executor, peer)
    executor.executor_request_queue.get_from_request_queue = root_get_requests
    peer._staged_responses = None

    for engine in engines:
        engine.enable_attention_dp = True
        engine.gather_all_responses = True
        engine.client_io_during_gpu_wait = stage_responses
        engine._loop_iteration = 0
        engine._staged_retirements = []
        engine.kv_cache_transceiver = None
        engine._free_request_resources = Mock()
        engine._release_multimodal_resources = Mock()
        engine._start_response_staging_iteration()
    peer.active_requests = [
        LlmRequest(
            request_id=request_id + 1,
            max_new_tokens=1,
            input_tokens=[1],
            sampling_config=SamplingConfig(),
            is_streaming=False,
        )
    ]

    def fetch(rank: int) -> None:
        engine = engines[rank]
        engine._fetch_and_enqueue_requests(engine.waiting_queue, 1, new_requests_hint=1)

    assert (
        executor.enqueue_request(
            _request(disagg_request_id=request_id, client_id=None, sequences=2)
        )
        == request_id
    )
    group.run(fetch)
    old_items = [engine.waiting_queue.pop_request() for engine in engines]
    assert [item.id for item in old_items] == [request_id, request_id]
    old = executor_request_to_llm_request(
        old_items[0].id, old_items[0].request, old_items[0].child_req_ids, False
    )
    (child,) = old.child_requests
    old.py_sequence_group.error_sent = True
    for sequence in (child, old):
        sequence.finish_by_reason(FinishReason.CANCELLED)
    old_routes = [Mock(), Mock()]
    for engine, route in zip(engines, old_routes):
        engine._response_channel.register([request_id], route)
    error = LlmResponse(
        request_id=request_id,
        client_id=request_id,
        error_msg="group failed",
        ends_sequence_group=True,
    )
    group.run(
        lambda rank: engines[rank]._gather_and_publish_responses(
            [(request_id, error)] if rank == 0 else []
        )
    )
    executor._do_terminate_request(child)
    executor._do_terminate_request(old)
    if stage_responses:
        with pytest.raises(ValueError, match="already in use"):
            executor.enqueue_request(_request(disagg_request_id=request_id))
    for engine in engines:
        engine._start_response_staging_iteration()
    assert request_id not in executor.executor_request_queue._inflight_request_ids
    assert len(peer._staged_responses or ()) == int(stage_responses)
    first_delivery = [
        engine.await_responses(request_id, datetime.timedelta(0)) for engine in engines
    ]
    assert first_delivery == [[error], [] if stage_responses else [error]]

    assert (
        executor.enqueue_request(_request(disagg_request_id=request_id, client_id=None))
        == request_id
    )
    group.run(fetch)
    new_items = [engine.waiting_queue.pop_request() for engine in engines]
    assert [item.id for item in new_items] == [request_id, request_id]
    for engine, initial, route in zip(engines, first_delivery, old_routes):
        engine._flush_staged_responses()
        assert initial + engine.await_responses(request_id, datetime.timedelta(0)) == [error]
        route.put_response.remote.assert_called_once_with(request_id, error)

    new_routes = [Mock(), Mock()]
    for engine, route in zip(engines, new_routes):
        engine._response_channel.register([request_id], route)
    replacement = LlmResponse(request_id=request_id, client_id=request_id)
    group.run(
        lambda rank: engines[rank]._gather_and_publish_responses(
            [(request_id, replacement)] if rank == 1 else []
        )
    )
    for engine, route in zip(engines, new_routes):
        engine._flush_staged_responses()
        assert engine.await_responses(request_id, datetime.timedelta(0)) == [replacement]
        route.put_response.remote.assert_called_once_with(request_id, replacement)
    for route in old_routes:
        route.put_response.remote.assert_called_once_with(request_id, error)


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


@pytest.mark.parametrize("world_size,pp_size", [(2, 1), (4, 4)])
def test_parallel_fetch_does_not_vote_without_retirement(
    executor: PyExecutor, world_size: int, pp_size: int
) -> None:
    executor.dist.world_size = world_size
    executor.dist.pp_size = pp_size
    executor.dist.tp_size = world_size // pp_size
    executor.dist.allgather = Mock(side_effect=AssertionError("unexpected retirement vote"))
    executor.executor_request_queue.get_from_request_queue = Mock(return_value=[])
    executor.request_broadcaster = Mock()
    executor.request_broadcaster.broadcast.return_value = []

    assert executor._fetch_new_requests(executor.waiting_queue, []) == []
    executor.dist.allgather.assert_not_called()
    assert not executor.request_broadcaster.broadcast.call_args.args[0]


@pytest.mark.parametrize(
    ("connector_pending", "optimized_context"),
    [(False, False), (True, False), (False, True)],
)
def test_tracked_transfer_polls_before_dispatched_owner_vote(
    executor: PyExecutor, connector_pending: bool, optimized_context: bool
) -> None:
    request_id = 1 << 40
    queue = executor.executor_request_queue
    queue.enqueue_request(_request(disagg_request_id=request_id))
    (item,) = queue.get_from_request_queue(datetime.timedelta(0), wait_for_batch=False)
    executor.dist.world_size = executor.dist.tp_size = 2
    queue.mark_dispatched_request_ids([item])
    executor._disagg_coordinator = SimpleNamespace(
        has_retiring_gen_receives=False,
        supports_logical_context_cancellation=lambda _request: False,
    )
    executor.kv_cache_transceiver = SimpleNamespace(kv_transfer_poll_interval_ms=75)
    retained = {
        request_id: executor_request_to_llm_request(
            item.id, item.request, item.child_req_ids, exclude_last_generation_logits=False
        )
    }
    executor.async_transfer_manager = SimpleNamespace(
        has_any_inflight_requests=lambda: bool(retained), requests_in_transfer=lambda: retained
    )
    connector = Mock()
    connector.has_pending_loads.return_value = connector_pending
    connector.take_finished_prefix_loads.return_value = []
    executor.kv_connector_manager = connector if connector_pending else None
    executor._has_pending_connector_transfers = MethodType(
        PyExecutor._has_pending_connector_transfers, executor
    )
    executor.executor_request_queue.get_from_request_queue = Mock(return_value=[])
    executor.request_broadcaster = Mock()
    executor.request_broadcaster.broadcast.return_value = []
    if optimized_context:
        executor._early_host_work = True
        executor.disable_overlap_scheduler = True
        executor._fatal_error = None
        executor._context_sends_pending = False
        executor.request_broadcaster.sync_clock = False
        executor.dist.tp_allgather_int64 = Mock(
            side_effect=lambda flags, **_kwargs: np.asarray([flags, flags])
        )

    assert executor._fetch_new_requests(executor.waiting_queue, []) == []
    assert executor.executor_request_queue.get_from_request_queue.call_args.args[0] == (
        datetime.timedelta(milliseconds=75)
    )
    assert executor.request_broadcaster.broadcast.call_args.args[0] == []
    assert executor.request_broadcaster.broadcast.call_args.kwargs["prefer_cpu"] is False

    retained.clear()
    connector.has_pending_loads.return_value = False
    executor.control_requests.append(RequestQueueItem(CONTROL_REQUEST_ID))
    assert executor._fetch_new_requests(executor.waiting_queue, []) == []
    assert executor.request_broadcaster.broadcast.call_args.args[0] == []
    executor.control_requests.clear()
    assert executor._fetch_new_requests(executor.waiting_queue, []) == []
    assert [item.id for item in executor.request_broadcaster.broadcast.call_args.args[0]] == [
        REQUEST_ID_RETIREMENT_VOTE_REQUEST_ID
    ]


@pytest.mark.parametrize("peer_ready", [False, True])
def test_multirank_transfer_poll_keeps_broadcast_transport_consistent(
    executor: PyExecutor, peer_ready: bool
) -> None:
    root, peer = executor, _make_executor()
    request_id = 1 << 40
    queue = root.executor_request_queue
    queue.enqueue_request(_request(disagg_request_id=request_id))
    (item,) = queue.get_from_request_queue(datetime.timedelta(0), wait_for_batch=False)
    retained_request = executor_request_to_llm_request(
        item.id, item.request, item.child_req_ids, exclude_last_generation_logits=False
    )

    for rank, engine in enumerate((root, peer)):
        engine.dist.rank = rank
        engine.dist.world_size = engine.dist.tp_size = 2
        engine._disagg_coordinator = SimpleNamespace(
            has_retiring_gen_receives=False,
            supports_logical_context_cancellation=lambda _request: False,
        )
        engine.kv_cache_transceiver = SimpleNamespace(kv_transfer_poll_interval_ms=75)
        retained = {} if rank == 1 and peer_ready else {request_id: retained_request}
        engine.async_transfer_manager = SimpleNamespace(
            has_any_inflight_requests=lambda retained=retained: bool(retained),
            requests_in_transfer=lambda retained=retained: retained,
        )
        engine.executor_request_queue.get_from_request_queue = Mock(return_value=[])
        engine.request_broadcaster = Mock()
        engine.request_broadcaster.broadcast.return_value = []

    queue.mark_dispatched_request_ids([item])
    if peer_ready:
        peer._pending_request_id_releases.append((request_id, None))
    for engine in (root, peer):
        assert engine._fetch_new_requests(engine.waiting_queue, []) == []
    for engine in (root, peer):
        assert engine.request_broadcaster.broadcast.call_args.args[0] == []
        assert engine.request_broadcaster.broadcast.call_args.kwargs["prefer_cpu"] is False
    assert root.executor_request_queue.get_from_request_queue.call_args.args[0] == (
        datetime.timedelta(milliseconds=75)
    )
    assert (
        root.executor_request_queue.get_from_request_queue.call_args.kwargs["wait_for_batch"]
        is False
    )


@pytest.mark.parametrize(
    ("ready_ring", "connector_pending"),
    [(False, False), (True, False), (True, True)],
    ids=["idle-transfer", "ring-no-connector", "ring-with-connector"],
)
def test_pp_transfer_poll_does_not_delay_ready_termination(
    executor: PyExecutor, ready_ring: bool, connector_pending: bool
) -> None:
    executor.dist.world_size = executor.dist.pp_size = 2
    executor.dist.has_pp = True
    executor.dist.is_first_pp_rank = True
    executor.dist.is_last_pp_rank = False
    executor.dist.next_pp_rank = 1
    executor.dist.isend_object = Mock(return_value=Mock())
    queue = executor.executor_request_queue
    transfer_id = 1 << 40
    queue.enqueue_request(_request(disagg_request_id=transfer_id))
    if ready_ring:
        queue.enqueue_request(_request(disagg_request_id=transfer_id + 1))
    dispatched = queue.get_from_request_queue(datetime.timedelta(0), wait_for_batch=False)
    queue.mark_dispatched_request_ids(dispatched)
    assert queue.has_dispatched_request_ids()
    queue.batch_wait_timeout_ms = 250
    executor.kv_cache_transceiver = SimpleNamespace(kv_transfer_poll_interval_ms=5000)
    executor._disagg_coordinator = Mock(has_retiring_gen_receives=False)
    executor._disagg_coordinator.supports_logical_context_cancellation.return_value = False
    executor._maybe_advance_benchmark_stage = Mock()
    transfer = executor_request_to_llm_request(
        dispatched[0].id,
        dispatched[0].request,
        dispatched[0].child_req_ids,
        exclude_last_generation_logits=False,
    )
    executor.async_transfer_manager = SimpleNamespace(
        has_any_inflight_requests=lambda: True,
        requests_in_transfer=lambda: {transfer.py_request_id: transfer},
    )
    connector = Mock()
    connector.capacity_only = False
    connector.has_pending_loads.return_value = connector_pending
    connector.take_finished_prefix_loads.return_value = []
    executor.kv_connector_manager = connector if connector_pending else None
    executor._has_pending_connector_transfers = MethodType(
        PyExecutor._has_pending_connector_transfers, executor
    )
    handler = DisaggPPTerminationHandler(executor.dist, Mock())
    executor._disagg_pp_termination_handler = handler
    if ready_ring:
        terminating = executor_request_to_llm_request(
            dispatched[1].id,
            dispatched[1].request,
            dispatched[1].child_req_ids,
            exclude_last_generation_logits=False,
        )
        handler.terminate(terminating)

    blocking_get_timeouts = []
    original_get = queue.request_queue.get

    def get_without_blocking(*args, **kwargs):
        timeout = kwargs.get("timeout")
        if kwargs.get("block", True) and (timeout is None or timeout > 0):
            if ready_ring:
                raise AssertionError("pipeline termination blocked on admission queue")
            blocking_get_timeouts.append(timeout)
            raise Empty
        return original_get(*args, **kwargs)

    queue.request_queue.get = Mock(side_effect=get_without_blocking)
    fetch = Mock(wraps=queue.get_from_request_queue)
    queue.get_from_request_queue = fetch
    executor.request_broadcaster = Mock()
    executor.request_broadcaster.broadcast.return_value = []

    assert executor._fetch_new_requests(executor.waiting_queue, []) == []
    assert fetch.call_args.args[0] == datetime.timedelta(milliseconds=0 if ready_ring else 5000)
    assert fetch.call_args.kwargs["wait_for_batch"] is not ready_ring
    if not ready_ring:
        assert len(blocking_get_timeouts) == 2
        assert blocking_get_timeouts[0] == 5.0
        assert 0 < blocking_get_timeouts[1] <= 0.25
    if ready_ring:
        assert (
            executor.request_broadcaster.broadcast.call_args.kwargs["prefer_cpu"]
            is not connector_pending
        )
        executor._flush_pending_transfer_responses = Mock()
        executor._progress_idle_pp_iteration(0, False)
        assert executor.dist.isend_object.call_args.args[0] == {
            "ready": {transfer_id + 1: 1},
            "term": [],
        }


@pytest.mark.parametrize("root_first", [False, True])
@pytest.mark.parametrize("poll_interval_ms", [5, 75])
def test_owner_retirement_poll_waits_for_both_transfer_orders(
    executor: PyExecutor, root_first: bool, poll_interval_ms: int
) -> None:
    root, peer = executor, _make_executor()
    request_id = 1 << 40
    queue = root.executor_request_queue
    queue.enqueue_request(_request(disagg_request_id=request_id))
    (item,) = queue.get_from_request_queue(datetime.timedelta(0), wait_for_batch=False)
    queue.batch_wait_timeout_ms = 250
    root._response_channel.register([request_id], Mock())
    request = executor_request_to_llm_request(
        item.id, item.request, item.child_req_ids, exclude_last_generation_logits=False
    )
    transfer_by_rank = [{request_id: request}, {request_id: request}]
    transfer_by_rank[0 if root_first else 1].clear()
    group, fetch = _checked_tp_fetch_pair(root, peer)

    for rank, engine in enumerate((root, peer)):
        engine._disagg_coordinator = SimpleNamespace(
            has_retiring_gen_receives=False,
            supports_logical_context_cancellation=lambda _request: False,
        )
        engine.kv_cache_transceiver = SimpleNamespace(kv_transfer_poll_interval_ms=poll_interval_ms)
        engine.async_transfer_manager = SimpleNamespace(
            has_any_inflight_requests=lambda rank=rank: bool(transfer_by_rank[rank]),
            requests_in_transfer=lambda rank=rank: transfer_by_rank[rank],
        )

    queue.mark_dispatched_request_ids([item])
    if root_first:
        root._pending_request_id_releases.append((request_id, None))
    else:
        peer._pending_request_id_releases.append((request_id, None))

    assert group.run(fetch) == [[], []]
    for engine in (root, peer):
        assert engine.request_broadcaster.broadcast.call_args.kwargs["prefer_cpu"] is False
    assert queue.has_dispatched_request_ids()
    assert (
        root.executor_request_queue.get_from_request_queue.call_args.kwargs["wait_for_batch"]
        is False
    )

    if root_first:
        assert root._cp_retired_request_ids == {(request_id, None): {0}}
        root._next_request_id_vote_time = float("inf")
        for _ in range(3):
            assert group.run(fetch) == [[], []]
            assert root.executor_request_queue.get_from_request_queue.call_args.args[0] == (
                datetime.timedelta(milliseconds=min(50, poll_interval_ms))
            )
            assert (
                root.executor_request_queue.get_from_request_queue.call_args.kwargs[
                    "wait_for_batch"
                ]
                is False
            )
            assert sum(name == "allgather" for name, _ in group.rank(0).calls) == 1
        transfer_by_rank[1].clear()
        peer._pending_request_id_releases.append((request_id, None))
        root._next_request_id_vote_time = 0.0
    else:
        assert root.executor_request_queue.get_from_request_queue.call_args.args[0] == (
            datetime.timedelta(milliseconds=poll_interval_ms)
        )
        assert not any(name == "allgather" for name, _ in group.rank(0).calls)
        transfer_by_rank[0].clear()
        root._pending_request_id_releases.append((request_id, None))

    assert group.run(fetch) == [[], []]
    assert sum(name == "allgather" for name, _ in group.rank(0).calls) == (2 if root_first else 1)
    assert not queue.has_dispatched_request_ids()
    assert request_id not in root._response_channel.result_wait_queues


def test_local_overlap_hold_does_not_wait_for_remote_retirement(executor: PyExecutor) -> None:
    executor.dist.world_size = executor.dist.tp_size = 2
    peer = _make_executor()
    queue = executor.executor_request_queue
    request_id = 1 << 40
    queue.enqueue_request(_request(disagg_request_id=request_id))
    (item,) = queue.get_from_request_queue(datetime.timedelta(0), wait_for_batch=False)
    queue.mark_dispatched_request_ids([item])
    held_request = executor_request_to_llm_request(
        item.id, item.request, item.child_req_ids, exclude_last_generation_logits=False
    )
    peer_request = executor_request_to_llm_request(
        item.id, item.request, item.child_req_ids, exclude_last_generation_logits=False
    )
    batch = ScheduledRequests()
    batch.append_context_request(held_request)
    executor._hold_overlap_request_ids(batch)
    assert executor._overlap_request_id_holds == {id(held_request): 1}
    group, fetch = _checked_tp_fetch_pair(executor, peer)
    for engine in (executor, peer):
        engine._free_request_resources = Mock()
        engine._release_multimodal_resources = Mock()

    peer._do_terminate_request(peer_request)
    assert peer._pending_request_id_releases == [(request_id, None)]
    group.run(lambda rank: (executor, peer)[rank]._exchange_cp_request_id_releases())
    assert executor._cp_retired_request_ids == {(request_id, None): {1}}
    executor._next_request_id_vote_time = float("inf")

    assert group.run(fetch) == [[], []]
    assert [payload for name, payload in group.rank(1).calls if name == "allgather"] == [
        [(request_id, None)]
    ]
    assert queue.has_dispatched_request_ids()
    assert queue.get_from_request_queue.call_args.args[0] == datetime.timedelta(0)
    assert queue.get_from_request_queue.call_args.kwargs["wait_for_batch"] is False


@pytest.mark.parametrize("transfer_rank", [None, 0, 1])
def test_adp_pipeline_owner_wait_does_not_block_request_broadcast(
    executor: PyExecutor, transfer_rank: int | None
) -> None:
    root, peer = executor, _make_executor()
    queue = root.executor_request_queue
    queue.enqueue_request(_request(disagg_request_id=1 << 40))
    (item,) = queue.get_from_request_queue(datetime.timedelta(0), wait_for_batch=False)
    request = executor_request_to_llm_request(
        item.id, item.request, item.child_req_ids, exclude_last_generation_logits=False
    )
    root._next_request_id_vote_time = 10.19
    shared_states = [RankState(rank=0, num_pending_request_id_releases=1), RankState(rank=1)]

    for rank, engine in enumerate((root, peer)):
        engine.enable_attention_dp = True
        engine.dist.rank = engine.dist.tp_rank = rank
        engine.dist.world_size = 4
        engine.dist.tp_size = engine.dist.pp_size = 2
        engine.dist.has_pp = True
        engine.dist.mapping = SimpleNamespace(tp_group=[0, 1], pp_rank=0, cp_rank=0)
        engine.dist.tp_allreduce = Mock(return_value=1)
        engine.dist.pp_allgather = Mock(side_effect=AssertionError("early owner vote"))
        engine.adp_router = Mock(exclude_retiring_requests=False)
        engine.adp_router.gather_all_rank_states.return_value = shared_states
        engine.adp_router.route_requests.return_value = ({0: [], 1: []}, 0)
        engine.kv_cache_transceiver = SimpleNamespace(kv_transfer_poll_interval_ms=5)
        transfers = {item.id: request} if rank == transfer_rank else {}
        engine.async_transfer_manager = SimpleNamespace(
            has_any_inflight_requests=lambda transfers=transfers: bool(transfers),
            requests_in_transfer=lambda transfers=transfers: transfers,
        )
        engine._prefetched_rank_states = None
        engine._fetch_hint_enabled = False
        engine._kv_connector_deadlines = {}
        engine._enable_non_overlap_adp_forward_intent = True
        engine._disagg_coordinator = Mock(has_retiring_gen_receives=False)
        engine._disagg_coordinator.supports_logical_context_cancellation.return_value = False
        engine._maybe_advance_benchmark_stage = Mock()
        engine.max_num_active_requests = 8
        engine.num_fetch_requests_cur_rank = 0
        engine.executor_request_queue.get_from_request_queue = Mock(return_value=[])
        engine.request_broadcaster = Mock()
        engine.request_broadcaster.broadcast.return_value = []

    queue.mark_dispatched_request_ids([item])
    with patch("tensorrt_llm._torch.pyexecutor.py_executor.time.monotonic", return_value=10.0):
        for engine in (root, peer):
            assert engine._fetch_new_requests(engine.waiting_queue, []) == []
            engine.dist.tp_allreduce.assert_not_called()
            engine.dist.pp_allgather.assert_not_called()
            assert engine.request_broadcaster.broadcast.call_args.kwargs["prefer_cpu"] is False
            assert engine.request_broadcaster.broadcast.call_args.args[0] == []
    assert queue.get_from_request_queue.call_args.args[0] == datetime.timedelta(0)
    assert queue.get_from_request_queue.call_args.kwargs["wait_for_batch"] is False


def test_fresh_parallel_admission_keeps_batch_fill_wait(executor: PyExecutor) -> None:
    executor.dist.world_size = executor.dist.tp_size = 2
    executor.kv_cache_transceiver = None
    executor.executor_request_queue.batch_wait_timeout_ms = 250
    executor.executor_request_queue.enqueue_request(_request(disagg_request_id=1 << 40))
    fetch = Mock(return_value=[])
    executor.executor_request_queue.get_from_request_queue = fetch
    executor.dist.allgather = Mock(side_effect=AssertionError("unexpected retirement vote"))
    executor.request_broadcaster = Mock()
    executor.request_broadcaster.broadcast.return_value = []

    assert executor._fetch_new_requests(executor.waiting_queue, []) == []
    assert fetch.call_args.kwargs["wait_for_batch"] is True
    assert executor.request_broadcaster.broadcast.call_args.args[0] == []
    executor.dist.allgather.assert_not_called()


def test_adp_held_lane_shares_idle_decision_before_transfer_poll() -> None:
    root, peer = _make_executor(), _make_executor()
    held_request = LlmRequest(
        request_id=42,
        max_new_tokens=1,
        input_tokens=[1],
        sampling_config=SamplingConfig(),
        is_streaming=False,
    )
    batch = ScheduledRequests()
    batch.append_context_request(held_request)
    peer._hold_overlap_request_ids(batch)

    for rank, engine in enumerate((root, peer)):
        engine.dist.rank = engine.dist.tp_rank = rank
        engine.dist.world_size = 4
        engine.dist.tp_size = engine.dist.pp_size = 2
        engine.dist.has_pp = True
        engine.dist.mapping = SimpleNamespace(tp_group=[0, 1], pp_rank=0, cp_rank=0)
        engine.dist.pp_allgather = Mock(side_effect=lambda payload: [payload, (False, 0, 0)])
        engine.dist.tp_allreduce = Mock(side_effect=AssertionError("unshared idle poll"))
        engine.enable_attention_dp = True
        engine._kv_connector_deadlines = {}
        engine._fetch_hint_enabled = False
        engine._prefetched_rank_states = None
        engine._enable_non_overlap_adp_forward_intent = True
        engine._disagg_coordinator = Mock(has_retiring_gen_receives=False)
        engine._maybe_advance_benchmark_stage = Mock()
        engine.async_transfer_manager = _transfer_manager(held_request if engine is peer else None)
        engine.kv_cache_transceiver = SimpleNamespace(kv_transfer_poll_interval_ms=1000)
        engine.adp_router = Mock(exclude_retiring_requests=False)
        engine.adp_router.route_requests.return_value = ({0: [], 1: []}, 0)
        engine.max_num_active_requests = 8
        engine.num_fetch_requests_cur_rank = 0
        engine.executor_request_queue.get_from_request_queue = Mock(return_value=[])
        engine.request_broadcaster = Mock()
        engine.request_broadcaster.broadcast.return_value = []

    shared_states = [RankState(rank=0), RankState(rank=1, num_retiring_requests=1)]
    root.adp_router.gather_all_rank_states.return_value = shared_states
    peer.adp_router.gather_all_rank_states.return_value = shared_states
    assert peer._fetch_new_requests(peer.waiting_queue, []) == []
    peer_hint = peer.adp_router.gather_all_rank_states.call_args.kwargs[
        "num_retiring_request_id_holds"
    ]
    assert peer_hint == 1
    assert root._fetch_new_requests(root.waiting_queue, []) == []
    root_hint = root.adp_router.gather_all_rank_states.call_args.kwargs[
        "num_retiring_request_id_holds"
    ]
    assert root_hint == 0
    for engine in (root, peer):
        engine.dist.tp_allreduce.assert_not_called()
        engine.dist.pp_allgather.assert_not_called()
        assert (
            engine.adp_router.gather_all_rank_states.call_args.kwargs[
                "num_pending_request_id_releases"
            ]
            == 0
        )
        assert engine.request_broadcaster.broadcast.call_args.args[0] == []
        assert engine.request_broadcaster.broadcast.call_args.kwargs["prefer_cpu"] is False


@pytest.mark.parametrize("cp_size,pp_size", [(1, 2), (2, 1)])
def test_adp_held_lane_skips_batch_fill_without_owner_vote(cp_size: int, pp_size: int) -> None:
    _assert_adp_held_lane_batch_fill_choice(cp_size, pp_size, waiting_requests=False)


@pytest.mark.parametrize("cp_size,pp_size", [(1, 2), (2, 1)])
def test_adp_held_lane_waits_to_fill_with_queued_requests(cp_size: int, pp_size: int) -> None:
    _assert_adp_held_lane_batch_fill_choice(cp_size, pp_size, waiting_requests=True)


def _assert_adp_held_lane_batch_fill_choice(
    cp_size: int, pp_size: int, waiting_requests: bool
) -> None:
    tp_size = 2
    engines = [_make_executor() for _ in range(tp_size * cp_size)]
    root = engines[0]
    held_request = LlmRequest(
        request_id=42,
        max_new_tokens=1,
        input_tokens=[1],
        sampling_config=SamplingConfig(),
        is_streaming=False,
    )
    batch = ScheduledRequests()
    batch.append_context_request(held_request)
    engines[-1]._hold_overlap_request_ids(batch)
    group = FakeDistGroup(len(engines), tp_size=tp_size, cp_size=cp_size)
    if waiting_requests:
        for engine in engines:
            engine.waiting_queue.add_requests([RequestQueueItem(88, request=_request())])

    def gather_tp(rank: int, row: list[int], cp_rank: int) -> np.ndarray:
        if cp_size == 1:
            return group.rank(rank).tp_allgather_int64(row)
        rows = group.rank(rank)._gather(group.world_rendezvous(), "tp_allgather_int64", row)
        return np.asarray([rows[dp_rank * cp_size + cp_rank] for dp_rank in range(tp_size)])

    for rank, engine in enumerate(engines):
        dp_rank, cp_rank = divmod(rank, cp_size)
        engine.dist.rank, engine.dist.tp_rank, engine.dist.cp_rank = rank, dp_rank, cp_rank
        engine.dist.world_size = tp_size * cp_size * pp_size
        engine.dist.tp_size, engine.dist.cp_size, engine.dist.pp_size = tp_size, cp_size, pp_size
        engine.dist.has_cp_helix = cp_size > 1
        engine.dist.has_pp = pp_size > 1
        engine.dist.mapping = SimpleNamespace(
            tp_group=[peer_rank * cp_size + cp_rank for peer_rank in range(tp_size)],
            pp_rank=0,
            cp_rank=cp_rank,
        )
        if cp_size > 1:
            engine.dist.cp_allgather_int64 = lambda row, rank=rank: np.asarray(
                group.rank(rank)._gather(group.tp_rendezvous(rank), "cp_allgather_int64", row)
            )
        else:
            engine.dist.cp_allgather_int64 = lambda row: np.asarray([row])
        engine.dist.tp_allgather_int64 = lambda row, rank=rank, cp_rank=cp_rank: gather_tp(
            rank, row, cp_rank
        )
        engine.dist.pp_allgather = Mock(side_effect=lambda payload: [payload, (False, 0, 0)])
        engine.dist.tp_allreduce = Mock(side_effect=AssertionError("unshared idle poll"))
        engine.enable_attention_dp = True
        engine._kv_connector_deadlines = {}
        engine._fetch_hint_enabled = False
        engine._prefetched_rank_states = None
        engine._enable_non_overlap_adp_forward_intent = True
        engine._disagg_coordinator = Mock(has_retiring_gen_receives=False)
        engine._maybe_advance_benchmark_stage = Mock()
        engine.async_transfer_manager = _transfer_manager(
            held_request if engine is engines[-1] else None
        )
        engine.kv_cache_transceiver = SimpleNamespace(kv_transfer_poll_interval_ms=1000)
        engine.adp_router = DefaultADPRouter(engine.dist)
        engine.max_num_active_requests = 8
        engine.num_fetch_requests_cur_rank = 0
        engine.executor_request_queue.batch_wait_timeout_ms = 10_000
        engine.request_broadcaster = SimpleNamespace(
            broadcast=lambda requests, rank=rank, **_kwargs: _checked_broadcast(
                group, rank, requests
            ),
            deliver_prompts=lambda _requests: None,
        )

    def fetch(rank: int) -> list[LlmRequest]:
        engine = engines[rank]
        return engine._fetch_new_requests(engine.waiting_queue, [])

    root.executor_request_queue.max_batch_size = 1
    request_queue = root.executor_request_queue.request_queue
    original_get = request_queue.get
    blocking_gets = []

    def observe_get(block: bool = True, timeout: float | None = None) -> RequestQueueItem:
        if block:
            blocking_gets.append(timeout)
            raise Empty
        return original_get(block=block, timeout=timeout)

    with patch.object(request_queue, "get", side_effect=observe_get):
        assert group.run(fetch) == [[]] * len(engines)

    assert bool(blocking_gets) is waiting_requests
    assert all(timeout is not None and timeout > 0 for timeout in blocking_gets)
    for engine in engines:
        engine.dist.tp_allreduce.assert_not_called()
        engine.dist.pp_allgather.assert_not_called()
    assert all(
        [payload for collective, payload in group.rank(rank).calls if collective == "broadcast"]
        == [[]]
        for rank in range(len(engines))
    )


def test_control_deferred_admission_waits_to_fill_batch_without_owner_vote(
    executor: PyExecutor,
) -> None:
    root, peer = executor, _make_executor()
    request_id = 1 << 40
    root.executor_request_queue.enqueue_request(_request(disagg_request_id=request_id))
    control = RequestQueueItem(CONTROL_REQUEST_ID, control_requires_drain=True)
    group = FakeDistGroup(2, 2)

    for rank, engine in enumerate((root, peer)):
        engine.dist.rank = rank
        engine.dist.world_size = engine.dist.tp_size = 2
        engine.kv_cache_transceiver = None
        engine.adp_router = DefaultADPRouter(engine.dist)
        engine.async_transfer_manager = SimpleNamespace(requests_in_transfer=lambda: {})
        engine._disagg_coordinator = Mock(has_retiring_gen_receives=False)
        engine.control_requests = [control]
        engine.dist.allgather = Mock(side_effect=AssertionError("premature owner vote"))
        engine.request_broadcaster = SimpleNamespace(
            broadcast=lambda requests, rank=rank, **_kwargs: _checked_broadcast(
                group, rank, requests
            )
        )

    def fetch(rank: int) -> list[LlmRequest]:
        engine = (root, peer)[rank]
        return engine._fetch_new_requests(engine.waiting_queue, [])

    assert group.run(fetch) == [[], []]
    assert [item.id for item in root.request_accumulated] == [request_id]
    for engine in (root, peer):
        engine.control_requests.clear()
    root.executor_request_queue.max_batch_size = 2
    root.executor_request_queue.batch_wait_timeout_ms = 250
    followup_id = request_id + 1
    request_queue = root.executor_request_queue.request_queue
    original_get = request_queue.get
    blocking_gets = []

    def add_followup_when_blocking(
        block: bool = True, timeout: float | None = None
    ) -> RequestQueueItem:
        if block:
            blocking_gets.append(timeout)
            if len(blocking_gets) == 1:
                root.executor_request_queue.enqueue_request(_request(disagg_request_id=followup_id))
        return original_get(block=block, timeout=timeout)

    with patch.object(request_queue, "get", side_effect=add_followup_when_blocking):
        assert group.run(fetch) == [[], []]
    assert blocking_gets
    root_broadcasts = [
        payload for collective, payload in group.rank(0).calls if collective == "broadcast"
    ]
    assert [item.id for item in root_broadcasts[-1]] == [request_id, followup_id]
    root.dist.allgather.assert_not_called()
    peer.dist.allgather.assert_not_called()


def test_ray_broadcast_transport_remains_shared_while_owner_is_busy() -> None:
    root = _make_executor()
    peer = _make_executor()
    for rank, engine in enumerate((root, peer)):
        engine.dist.rank = rank
        engine.dist.world_size = engine.dist.tp_size = 2
        engine.dist.supports_single_round_broadcast = True
        engine._disable_mpi = True
        engine.kv_cache_transceiver = None
        engine.request_broadcaster = Mock(prefer_cpu_next=False)
        engine.request_broadcaster.broadcast.return_value = []
        engine.executor_request_queue.get_from_request_queue = Mock(return_value=[])
    held_request = LlmRequest(
        request_id=42,
        max_new_tokens=1,
        input_tokens=[1],
        sampling_config=SamplingConfig(),
        is_streaming=False,
    )
    batch = ScheduledRequests()
    batch.append_context_request(held_request)
    peer._hold_overlap_request_ids(batch)

    for engine in (root, peer):
        assert engine._fetch_new_requests(engine.waiting_queue, []) == []
        assert engine.request_broadcaster.broadcast.call_args.kwargs["prefer_cpu"] is False
    assert root.executor_request_queue.get_from_request_queue.call_args.args[
        0
    ] == datetime.timedelta(0)
    assert root.request_broadcaster.broadcast.call_args.kwargs["idle_after_fetch"] is True
    assert peer.request_broadcaster.broadcast.call_args.kwargs["idle_after_fetch"] is False

    for engine in (root, peer):
        engine.request_broadcaster.prefer_cpu_next = True
        assert engine._fetch_new_requests(engine.waiting_queue, []) == []
        assert engine.request_broadcaster.broadcast.call_args.kwargs["prefer_cpu"] is True
    assert root.executor_request_queue.get_from_request_queue.call_args.args[
        0
    ] == datetime.timedelta(seconds=1200)


def test_ray_transfer_poll_moves_peer_to_cpu_before_host_wait() -> None:
    group = FakeDistGroup(2, 2)
    engines = [_make_executor(), _make_executor()]
    cpu_probes = [[], []]
    for rank, engine in enumerate(engines):
        dist = group.rank(rank)
        dist.supports_single_round_broadcast = True
        dist.mapping = SimpleNamespace(tp_group=[0, 1], pp_rank=0, cp_rank=0)
        original_broadcast_int64 = dist.broadcast_int64

        def record_probe(
            values, root=0, prefer_cpu=False, rank=rank, broadcast=original_broadcast_int64
        ):
            cpu_probes[rank].append(prefer_cpu)
            return broadcast(values, root=root, prefer_cpu=prefer_cpu)

        dist.broadcast_int64 = record_probe
        engine.dist = dist
        engine._disable_mpi = True
        engine.request_broadcaster = RequestBroadcaster(dist, engine.hang_detector)
        engine.executor_request_queue.get_from_request_queue = Mock(return_value=[])
        engine.kv_cache_transceiver = SimpleNamespace(
            kv_transfer_poll_interval_ms=5000, has_pending_agent_recovery=False
        )
        engine.async_transfer_manager = SimpleNamespace(
            requests_in_transfer=lambda: {42: object()},
            has_any_inflight_requests=lambda: True,
        )
        engine._disagg_coordinator = Mock(has_retiring_gen_receives=False)
        engine._has_pending_context_retirement = Mock(return_value=False)

    envelope = RequestQueueItem(42)
    group.run(
        lambda rank: engines[rank].request_broadcaster.broadcast(
            [envelope] if rank == 0 else [], prefer_cpu=True, coordinate_idle=True
        )
    )
    assert all(not engine.request_broadcaster.prefer_cpu_next for engine in engines)

    def fetch(rank):
        engine = engines[rank]
        engine._fetch_and_enqueue_requests(engine.waiting_queue, 0)

    group.run(fetch)
    assert engines[0].executor_request_queue.get_from_request_queue.call_args.args[
        0
    ] == datetime.timedelta(0)
    assert all(engine.request_broadcaster.prefer_cpu_next for engine in engines)

    group.run(fetch)
    assert engines[0].executor_request_queue.get_from_request_queue.call_args.args[
        0
    ] == datetime.timedelta(seconds=5)
    assert [probes[-1] for probes in cpu_probes] == [True, True]
    assert all(group.rank(rank).calls[-1][0] == "broadcast_int64" for rank in range(2))

    # An ordinary idle pass can also wait to fill a batch after its initial
    # nonblocking read. The transport transition must precede that second wait.
    for engine in engines:
        engine.kv_cache_transceiver = None
        engine.async_transfer_manager = SimpleNamespace(
            requests_in_transfer=lambda: {}, has_any_inflight_requests=lambda: False
        )
        engine.executor_request_queue.batch_wait_timeout_ms = 250
    group.run(
        lambda rank: engines[rank].request_broadcaster.broadcast(
            [RequestQueueItem(43)] if rank == 0 else [],
            prefer_cpu=True,
            coordinate_idle=True,
        )
    )
    assert all(not engine.request_broadcaster.prefer_cpu_next for engine in engines)
    root_queue = engines[0].executor_request_queue
    real_fetch = ExecutorRequestQueue.get_from_request_queue.__get__(root_queue)
    requested_waits = []

    def empty_get(block=True, timeout=None):
        if timeout is not None and timeout > 0:
            requested_waits.append(timeout)
        raise Empty

    with (
        patch.object(root_queue, "get_from_request_queue", wraps=real_fetch),
        patch.object(root_queue.request_queue, "get", side_effect=empty_get),
    ):
        group.run(fetch)
        assert requested_waits == []
        assert all(engine.request_broadcaster.prefer_cpu_next for engine in engines)

        probe_counts = [len(probes) for probes in cpu_probes]
        group.run(fetch)
        assert requested_waits[0] == pytest.approx(1200.0)
        assert [len(probes) for probes in cpu_probes] == [n + 1 for n in probe_counts]
        assert [probes[-1] for probes in cpu_probes] == [True, True]

    # A ready item keeps the configured fill wait. The second arrives during
    # that read, so both requests use the existing nonempty GPU envelope.
    group.run(
        lambda rank: engines[rank].request_broadcaster.broadcast(
            [RequestQueueItem(44)] if rank == 0 else [],
            prefer_cpu=True,
            coordinate_idle=True,
        )
    )
    assert all(not engine.request_broadcaster.prefer_cpu_next for engine in engines)
    root_queue.max_batch_size = 2
    first_id = root_queue.enqueue_request(_request(client_id=201))
    real_get = root_queue.request_queue.get
    second_ids = []
    fill_waits = []
    probe_counts = [len(probes) for probes in cpu_probes]

    def fill_get(block=True, timeout=None):
        if block and timeout is not None and timeout > 0:
            fill_waits.append(timeout)
            if not second_ids:
                second_ids.append(root_queue.enqueue_request(_request(client_id=202)))
        return real_get(block=block, timeout=timeout)

    with (
        patch.object(root_queue, "get_from_request_queue", wraps=real_fetch),
        patch.object(root_queue.request_queue, "get", side_effect=fill_get),
    ):
        group.run(fetch)
    assert fill_waits and 0 < fill_waits[0] <= 0.25
    assert [item.id for item in engines[0].waiting_queue] == [first_id, *second_ids]
    assert [item.id for item in engines[1].waiting_queue] == [first_id, *second_ids]
    assert [len(probes) for probes in cpu_probes] == probe_counts
    assert all(group.rank(rank).calls[-1][0] == "broadcast_or_none" for rank in range(2))
    assert all(not engine.request_broadcaster.prefer_cpu_next for engine in engines)


@pytest.mark.parametrize("tp_size,cp_size", [(2, 1), (1, 2)])
def test_plain_cp_retains_id_during_peer_resource_update(
    executor: PyExecutor, tp_size: int, cp_size: int
) -> None:
    request_id = 1 << 40
    queue = executor.executor_request_queue
    assert queue.enqueue_request(_request(disagg_request_id=request_id)) == request_id
    item = queue.request_queue.get_nowait()
    root_request, peer_request = (
        executor_request_to_llm_request(
            item.id, item.request, item.child_req_ids, exclude_last_generation_logits=False
        )
        for _ in range(2)
    )
    executor.dist.tp_size, executor.dist.cp_size = tp_size, cp_size
    executor.dist.pp_size, executor.dist.world_size = 2, 4
    executor.dist.has_pp = True
    executor.dist.is_first_pp_rank = True
    executor.dist.is_last_pp_rank = False
    executor.dist.mapping = SimpleNamespace(
        tp_group=list(range(0, tp_size * cp_size, cp_size)), pp_rank=0, cp_rank=0
    )
    executor._response_channel.register([request_id], Mock())
    queue.get_from_request_queue = Mock(return_value=[])

    peer = _make_executor()
    peer.dist.rank = 1
    peer.dist.tp_size, peer.dist.cp_size = tp_size, cp_size
    peer.dist.tp_rank = int(tp_size > 1)
    peer.dist.cp_rank = int(cp_size > 1)
    peer.dist.pp_size, peer.dist.world_size = 2, 4
    peer.dist.has_pp = True
    peer.dist.is_first_pp_rank = True
    peer.dist.is_last_pp_rank = False
    peer.dist.mapping = SimpleNamespace(
        tp_group=[peer.dist.cp_rank + cp_size * rank for rank in range(tp_size)],
        pp_rank=0,
        cp_rank=peer.dist.cp_rank,
    )

    root_batch = _pp_completed_batch(executor, root_request)
    peer_batch = _pp_completed_batch(peer, peer_request)
    other_releases = [[], []]
    sent = []

    def exchange(releases):
        sent.append(releases)
        peer_releases = list(peer._pending_request_id_releases)
        peer._pending_request_id_releases.clear()
        ready = [list(row) for row in other_releases]
        for row in other_releases:
            row.clear()
        return [releases, peer_releases, *ready]

    executor.dist.allgather = exchange

    def reject_during_update(*_args, **_kwargs) -> None:
        with pytest.raises(ValueError, match="already in use"):
            queue.enqueue_request(_request(disagg_request_id=request_id))

    executor.resource_manager.update_resources.side_effect = reject_during_update
    executor._handle_executed_batch(root_batch)

    with pytest.raises(ValueError, match="already in use"):
        queue.enqueue_request(_request(disagg_request_id=request_id))
    for other_owner in other_releases:
        other_owner.append((request_id, None))
        executor._next_request_id_vote_time = 0.0
        assert executor._fetch_new_requests(executor.waiting_queue, []) == []
        assert request_id in executor._response_channel.result_wait_queues
        with pytest.raises(ValueError, match="already in use"):
            queue.enqueue_request(_request(disagg_request_id=request_id))

    def reject_during_peer_update(*args, **kwargs) -> None:
        assert executor._fetch_new_requests(executor.waiting_queue, []) == []
        reject_during_update(*args, **kwargs)
        assert request_id in executor._response_channel.result_wait_queues

    peer.resource_manager.update_resources.side_effect = reject_during_peer_update
    peer._handle_executed_batch(peer_batch)
    executor._next_request_id_vote_time = 0.0
    assert executor._fetch_new_requests(executor.waiting_queue, []) == []
    assert request_id not in executor._response_channel.result_wait_queues
    assert queue.enqueue_request(_request(disagg_request_id=request_id)) == request_id
    assert executor._fetch_new_requests(executor.waiting_queue, []) == []
    assert sent[-1] == []


def test_adp_pipeline_dispatch_keeps_stage_zero_tp_peer_awake() -> None:
    root, peer = _make_executor(), _make_executor()
    root_row = []

    for rank, engine in enumerate((root, peer)):
        engine.dist.rank = engine.dist.tp_rank = rank
        engine.dist.tp_size = engine.dist.pp_size = 2
        engine.dist.world_size = 4
        engine.dist.has_pp = True
        engine.dist.mapping = SimpleNamespace(tp_group=[0, 1], pp_rank=0, cp_rank=0)
        engine.enable_attention_dp = True
        engine._kv_connector_deadlines = {}
        engine._fetch_hint_enabled = False
        engine._prefetched_rank_states = None
        engine._enable_non_overlap_adp_forward_intent = True
        engine._disagg_coordinator = Mock(has_retiring_gen_receives=False)
        engine._maybe_advance_benchmark_stage = Mock()
        engine.adp_router = DefaultADPRouter(engine.dist)
        engine.max_num_active_requests = 8
        engine.num_fetch_requests_cur_rank = 0
        engine.dist.pp_allgather = Mock(side_effect=AssertionError("busy PP exchange"))
        engine.dist.tp_allreduce = Mock(side_effect=AssertionError("unshared transfer poll"))

    request_id = 1 << 40
    queue = root.executor_request_queue
    queue.enqueue_request(_request(disagg_request_id=request_id))
    root._fetch_and_enqueue_requests(root.waiting_queue, 0)
    assert queue.has_dispatched_request_ids()
    assert root._next_request_id_vote_time > 0.0
    (item,) = list(root.waiting_queue)
    transfer_request = executor_request_to_llm_request(
        item.id, item.request, item.child_req_ids, exclude_last_generation_logits=False
    )
    root.waiting_queue = FCFSWaitingQueue()
    root._next_request_id_vote_time = float("inf")
    for engine in (root, peer):
        engine.async_transfer_manager = _transfer_manager(
            transfer_request if engine is root else None
        )
        engine.kv_cache_transceiver = SimpleNamespace(kv_transfer_poll_interval_ms=75)

    def gather_root(row):
        root_row[:] = row
        other = np.asarray(row).copy()
        other[0] = 1
        other[-1] = -1
        return np.asarray([row, other])

    def gather_peer(row):
        assert root_row
        return np.asarray([root_row, row])

    root.dist.tp_allgather_int64 = gather_root
    peer.dist.tp_allgather_int64 = gather_peer
    for engine in (root, peer):
        engine.request_broadcaster = Mock()
        engine.request_broadcaster.broadcast.return_value = []
        engine.executor_request_queue.get_from_request_queue = Mock(return_value=[])
        assert engine._fetch_new_requests(engine.waiting_queue, []) == []
        engine.dist.tp_allreduce.assert_not_called()
        engine.dist.pp_allgather.assert_not_called()
        assert engine.request_broadcaster.broadcast.call_args.kwargs["prefer_cpu"] is False


@pytest.mark.parametrize("downstream_first", [False, True])
def test_adp_pipeline_waits_for_downstream_resource_update(
    executor: PyExecutor, downstream_first: bool
) -> None:
    request_id = 1 << 40
    queue = executor.executor_request_queue
    assert queue.enqueue_request(_request(disagg_request_id=request_id)) == request_id
    item = queue.request_queue.get_nowait()
    root_request, downstream_request = (
        executor_request_to_llm_request(
            item.id, item.request, item.child_req_ids, exclude_last_generation_logits=False
        )
        for _ in range(2)
    )
    downstream = _make_executor()
    root_batch = _pp_completed_batch(executor, root_request)
    downstream_batch = _pp_completed_batch(downstream, downstream_request)
    executor._response_channel.register([request_id], Mock())
    executor._stage_responses = False

    def gather_tp(row):
        other_rank = np.asarray(row).copy()
        other_rank[0] = 1
        other_rank[-1] = -1
        return np.asarray([row, other_rank])

    submissions = {}
    barrier = threading.Barrier(2)
    sent = []
    broadcast_items = []
    broadcast_ready = threading.Event()
    for pp_rank, engine in enumerate((executor, downstream)):
        engine.enable_attention_dp = True
        engine.dist.rank = 2 * pp_rank
        engine.dist.pp_rank = pp_rank
        engine.dist.tp_size = engine.dist.pp_size = 2
        engine.dist.world_size = 4
        engine.dist.has_pp = True
        engine.dist.is_first_pp_rank = pp_rank == 0
        engine.dist.is_last_pp_rank = pp_rank == 1
        engine.dist.mapping = SimpleNamespace(
            tp_group=[2 * pp_rank, 2 * pp_rank + 1],
            pp_group=[0, 2],
            pp_rank=pp_rank,
            cp_rank=0,
        )

        def pp_gather(payload, rank=pp_rank):
            submissions[rank] = list(payload)
            barrier.wait(timeout=5)
            result = [list(submissions[index]) for index in (0, 1)]
            barrier.wait(timeout=5)
            sent.append((rank, list(payload)))
            return result

        engine.dist.pp_allgather = pp_gather
        engine.dist.tp_allgather_int64 = gather_tp
        engine.dist.tp_allreduce = Mock(
            side_effect=AssertionError("idle TP vote before PP retirement")
        )
        engine.dist.tp_gather = lambda payload: [payload, []]
        engine.adp_router = DefaultADPRouter(engine.dist)
        engine._kv_connector_deadlines = {}
        engine._fetch_hint_enabled = False
        engine._prefetched_rank_states = None
        engine._enable_non_overlap_adp_forward_intent = True
        engine._disagg_coordinator = Mock(has_retiring_gen_receives=False)
        engine.max_num_active_requests = 8
        engine.num_fetch_requests_cur_rank = 0
        engine.executor_request_queue.get_from_request_queue = Mock(return_value=[])

        def broadcast(requests, rank=pp_rank, **_kwargs):
            if rank == 0:
                broadcast_items[:] = requests
                broadcast_ready.set()
            else:
                assert broadcast_ready.wait(timeout=5)
            return list(broadcast_items)

        engine.request_broadcaster = Mock()
        engine.request_broadcaster.broadcast.side_effect = broadcast

    queue.mark_dispatched_request_ids([item])

    def advance(expected_vote: bool, root_active: list[LlmRequest] | None = None) -> None:
        broadcast_ready.clear()
        sent.clear()
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = [
                pool.submit(
                    executor._fetch_new_requests, executor.waiting_queue, root_active or []
                ),
                pool.submit(downstream._fetch_new_requests, downstream.waiting_queue, []),
            ]
            assert [result.result(timeout=8) for result in results] == [[], []]
        assert len(sent) == (2 if expected_vote else 0)
        assert (
            REQUEST_ID_RETIREMENT_VOTE_REQUEST_ID in [item.id for item in broadcast_items]
        ) is expected_vote
        for engine in (executor, downstream):
            engine.dist.tp_allreduce.assert_not_called()
            assert engine.request_broadcaster.broadcast.call_args.kwargs["prefer_cpu"] is False

    executor._next_request_id_vote_time = float("inf")
    for engine, active in ((executor, root_request), (downstream, downstream_request)):
        assert engine._fetch_new_requests(engine.waiting_queue, [active]) == []
        assert engine.request_broadcaster.broadcast.call_args.kwargs["prefer_cpu"] is False
    assert sent == []

    assert executor._fetch_new_requests(executor.waiting_queue, []) == []
    assert downstream._fetch_new_requests(downstream.waiting_queue, [downstream_request]) == []
    for engine in (executor, downstream):
        assert engine.request_broadcaster.broadcast.call_args.kwargs["prefer_cpu"] is False
    assert broadcast_items == []
    assert sent == []

    def reject_during_update(*_args, **_kwargs) -> None:
        with pytest.raises(ValueError, match="already in use"):
            queue.enqueue_request(_request(disagg_request_id=request_id))

    first, second = (
        ((downstream, downstream_batch), (executor, root_batch))
        if downstream_first
        else ((executor, root_batch), (downstream, downstream_batch))
    )
    first[0].resource_manager.update_resources.side_effect = reject_during_update
    first[0]._handle_executed_batch(first[1])
    with pytest.raises(ValueError, match="already in use"):
        queue.enqueue_request(_request(disagg_request_id=request_id))
    executor._next_request_id_vote_time = 0.0
    advance(expected_vote=True, root_active=[root_request] if downstream_first else [])
    assert {rank: payload for rank, payload in sent} == {
        first[0].dist.mapping.pp_rank: [(request_id, None)],
        second[0].dist.mapping.pp_rank: [],
    }
    assert executor._pp_retired_request_ids == {(request_id, None): {first[0].dist.mapping.pp_rank}}
    assert downstream._pp_retired_request_ids == executor._pp_retired_request_ids
    assert request_id in executor._response_channel.result_wait_queues

    executor._next_request_id_vote_time = float("inf")
    advance(expected_vote=False)
    if not downstream_first:
        assert executor.executor_request_queue.get_from_request_queue.call_args.args[0] == (
            datetime.timedelta(0)
        )

    def reject_during_second_update(*args, **kwargs) -> None:
        advance(expected_vote=False)
        reject_during_update(*args, **kwargs)

    second[0].resource_manager.update_resources.side_effect = reject_during_second_update
    second[0]._handle_executed_batch(second[1])
    executor._next_request_id_vote_time = 0.0
    advance(expected_vote=True)
    assert {rank: payload for rank, payload in sent} == {
        first[0].dist.mapping.pp_rank: [],
        second[0].dist.mapping.pp_rank: [(request_id, None)],
    }
    assert executor._pp_retired_request_ids == downstream._pp_retired_request_ids == {}
    assert executor._pending_request_id_releases == [(request_id, None)]
    assert any(payload == [] for _, payload in sent)
    executor._gather_and_publish_responses([])
    assert request_id not in executor._response_channel.result_wait_queues
    assert queue.enqueue_request(_request(disagg_request_id=request_id)) == request_id


@pytest.mark.parametrize("finish_first", [False, True])
def test_plain_tp_parked_owner_keeps_fetch_nonidle(
    executor: PyExecutor, finish_first: bool
) -> None:
    request_id = 1 << 40
    executor.executor_request_queue.enqueue_request(_request(disagg_request_id=request_id))
    (item,) = executor.executor_request_queue.get_from_request_queue(
        datetime.timedelta(0), wait_for_batch=False
    )
    root_request, peer_request = (
        executor_request_to_llm_request(
            item.id, item.request, item.child_req_ids, exclude_last_generation_logits=False
        )
        for _ in range(2)
    )
    peer = _make_executor()
    group, fetch = _checked_tp_fetch_pair(executor, peer)
    if finish_first:
        for rank, engine in enumerate((executor, peer)):
            engine._overlap_ctx_finish_first = True
            engine.disable_overlap_scheduler = False
            engine._fatal_error = None
            engine._context_sends_pending = False
            engine.async_transfer_manager = _transfer_manager()
            engine.request_broadcaster.sync_clock = False
            engine.dist.tp_allgather_int64 = group.rank(rank).tp_allgather_int64
        executor._next_request_id_vote_time = float("inf")
    for engine in (executor, peer):
        engine._free_request_resources = Mock()
        engine._release_multimodal_resources = Mock()
    executor.executor_request_queue.mark_dispatched_request_ids([item])
    batch = ScheduledRequests()
    batch.append_context_request(peer_request)
    peer._hold_overlap_request_ids(batch)
    if finish_first:

        def busy_fetch(rank: int) -> list[LlmRequest]:
            engine = (executor, peer)[rank]
            request = (root_request, peer_request)[rank]
            return engine._fetch_new_requests(engine.waiting_queue, [request])

        assert group.run(busy_fetch) == [[], []]
        for rank, engine in enumerate((executor, peer)):
            engine.request_broadcaster.broadcast.assert_not_called()
            assert not [
                payload
                for collective, payload in group.rank(rank).calls
                if collective == "allgather"
            ]
        executor.executor_request_queue.get_from_request_queue.assert_not_called()
    peer._do_terminate_request(peer_request)
    executor._do_terminate_request(root_request)
    assert peer._overlap_deferred_request_id_releases == {id(peer_request): peer_request}

    assert group.run(fetch) == [[], []]
    for engine in (executor, peer):
        engine.request_broadcaster.broadcast.assert_called_once()
        assert engine.request_broadcaster.broadcast.call_args.kwargs["prefer_cpu"] is False
    assert [
        payload for collective, payload in group.rank(0).calls if collective == "allgather"
    ] == [[(request_id, None)]]
    assert [
        payload for collective, payload in group.rank(1).calls if collective == "allgather"
    ] == [[]]
    assert executor._cp_retired_request_ids == {(request_id, None): {0}}
    assert executor.executor_request_queue.has_dispatched_request_ids()
    assert executor.executor_request_queue.get_from_request_queue.call_args.args[0] == (
        datetime.timedelta(0)
    )

    if finish_first:
        executor._next_request_id_vote_time = float("inf")
        assert group.run(fetch) == [[], []]
        assert executor.executor_request_queue.get_from_request_queue.call_args.args[0] == (
            datetime.timedelta(milliseconds=50)
        )
        assert (
            executor.executor_request_queue.get_from_request_queue.call_args.kwargs[
                "wait_for_batch"
            ]
            is False
        )
        for rank, engine in enumerate((executor, peer)):
            assert engine.request_broadcaster.broadcast.call_count == 2
            assert engine.request_broadcaster.broadcast.call_args.args[0] == []
            assert sum(collective == "allgather" for collective, _ in group.rank(rank).calls) == 1
        assert executor.executor_request_queue.has_dispatched_request_ids()

    peer._release_overlap_request_id_holds(batch)
    assert peer._pending_request_id_releases == [(request_id, None)]
    executor._next_request_id_vote_time = 0.0
    assert group.run(fetch) == [[], []]
    if finish_first:
        for engine in (executor, peer):
            assert engine.request_broadcaster.broadcast.call_count == 3
    assert not executor.executor_request_queue.has_dispatched_request_ids()
    assert (
        executor.executor_request_queue.enqueue_request(_request(disagg_request_id=request_id))
        == request_id
    )


def test_cp_partial_retirement_uses_the_same_fetch_on_both_ranks(executor: PyExecutor) -> None:
    request_id = 1 << 40
    peer = _make_executor()
    transfer_requests = [
        LlmRequest(
            request_id=request_id,
            max_new_tokens=1,
            input_tokens=[1],
            sampling_config=SamplingConfig(),
            is_streaming=False,
        )
        for _ in range(2)
    ]
    leader_row = []

    def gather_cp(row, cp_rank):
        local_row = np.asarray(row)
        if cp_rank == 0:
            leader_row.append(local_row.copy())
            other_row = local_row.copy()
            other_row[3:5] = 0
            return np.asarray([local_row, other_row])
        assert leader_row
        return np.asarray([leader_row[-1], local_row])

    def gather_tp(row):
        other_rank = np.asarray(row).copy()
        other_rank[0] = 1
        other_rank[-1] = -1
        return np.asarray([row, other_rank])

    for cp_rank, engine in enumerate((executor, peer)):
        engine.enable_attention_dp = True
        engine.dist.rank = cp_rank
        engine.dist.tp_size = engine.dist.cp_size = 2
        engine.dist.world_size = 4
        engine.dist.cp_rank = cp_rank
        engine.dist.has_cp_helix = True
        engine.dist.mapping = SimpleNamespace(
            tp_group=[cp_rank, cp_rank + 2], pp_rank=0, cp_rank=cp_rank
        )
        engine.dist.cp_allgather_int64 = lambda row, rank=cp_rank: gather_cp(row, rank)
        engine.dist.tp_allgather_int64 = gather_tp
        engine.dist.tp_allreduce = Mock(side_effect=AssertionError("idle vote diverged"))
        engine.adp_router = DefaultADPRouter(engine.dist)
        engine._kv_connector_deadlines = {}
        engine._fetch_hint_enabled = False
        engine._prefetched_rank_states = None
        engine._enable_non_overlap_adp_forward_intent = True
        engine._disagg_coordinator = Mock(has_retiring_gen_receives=False)
        engine._disagg_coordinator.supports_logical_context_cancellation.return_value = False
        engine.kv_cache_transceiver = Mock(kv_transfer_poll_interval_ms=1000)
        engine.async_transfer_manager = _transfer_manager(transfer_requests[cp_rank])
        engine._maybe_advance_benchmark_stage = Mock()
        engine.max_num_active_requests = 8
        engine.num_fetch_requests_cur_rank = 0
        engine.executor_request_queue.get_from_request_queue = Mock(return_value=[])
        engine.request_broadcaster = Mock()
        engine.request_broadcaster.broadcast.return_value = []

    assert executor.async_transfer_manager.end_transfer(transfer_requests[0])
    executor._free_request_resources = Mock()
    executor._release_multimodal_resources = Mock()
    executor._do_terminate_request(transfer_requests[0])
    assert executor._pending_request_id_releases == [(request_id, None)]
    assert not executor.async_transfer_manager.has_any_inflight_requests()
    assert peer.async_transfer_manager.requests_in_transfer() == {request_id: transfer_requests[1]}

    for engine in (executor, peer):
        assert engine._fetch_new_requests(engine.waiting_queue, []) == []
        engine.dist.tp_allreduce.assert_not_called()
        engine.request_broadcaster.broadcast.assert_called_once()
        assert engine.request_broadcaster.broadcast.call_args.kwargs["prefer_cpu"] is False
    assert executor._cp_retired_request_ids == {(request_id, None): {0}}
    assert peer._cp_retired_request_ids == {}
    assert executor.executor_request_queue.get_from_request_queue.call_args.args[
        0
    ] == datetime.timedelta(0)
    assert executor._pending_request_id_releases == []
    assert peer.async_transfer_manager.has_any_inflight_requests()

    for engine in (executor, peer):
        assert engine._fetch_new_requests(engine.waiting_queue, []) == []
        engine.dist.tp_allreduce.assert_not_called()
        assert engine.request_broadcaster.broadcast.call_count == 2
        assert engine.request_broadcaster.broadcast.call_args.kwargs["prefer_cpu"] is False
    assert executor._cp_retired_request_ids == {(request_id, None): {0}}
    assert peer.async_transfer_manager.has_any_inflight_requests()
    assert executor.executor_request_queue.get_from_request_queue.call_args.args[
        0
    ] == datetime.timedelta(0)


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
        pp_size=1,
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
    other._pending_transfer_responses = []
    other._pending_request_id_releases = []
    other._cp_ready_request_id_releases = []
    other._cp_retired_request_ids = {}
    other._overlap_request_id_holds = {}
    other._overlap_deferred_request_id_releases = {}
    other.adp_router = DefaultADPRouter(other.dist)
    other._free_request_resources = Mock()
    other._release_multimodal_resources = Mock()
    other.dist.tp_rank = 0
    other.dist.has_cp_helix = False
    group = FakeDistGroup(2, 1, cp_size=2)
    for rank, engine in enumerate((executor, other)):
        engine.dist.cp_allgather_int64 = lambda row, rank=rank: np.asarray(
            group.rank(rank)._gather(group.world_rendezvous(), "cp_allgather_int64", row),
            dtype=np.int64,
        )
        engine.dist.tp_allgather_int64 = group.rank(rank).tp_allgather_int64
        engine.dist.cp_allgather = Mock(side_effect=AssertionError("inline release used overflow"))

    def exchange_releases() -> None:
        def gather(rank: int) -> list[RankState]:
            engine = (executor, other)[rank]
            return engine.adp_router.gather_all_rank_states(
                [],
                num_pending_request_id_releases=len(engine._pending_request_id_releases),
                local_request_id_releases=tuple(engine._pending_request_id_releases),
            )

        group.run(gather)
        for engine in (executor, other):
            engine._exchange_cp_request_id_releases()

    first = executor_request_to_llm_request(
        item.id, item.request, item.child_req_ids, exclude_last_generation_logits=False
    )
    second = executor_request_to_llm_request(
        item.id, item.request, item.child_req_ids, exclude_last_generation_logits=False
    )
    executor._do_terminate_request(first)
    with pytest.raises(ValueError, match="already in use"):
        executor.executor_request_queue.enqueue_request(_request(disagg_request_id=request_id))

    exchange_releases()
    executor._gather_and_publish_responses([])
    if gather_all:
        other._gather_and_publish_responses([])
    assert executor._pending_request_id_releases == []
    assert executor._cp_retired_request_ids == {(request_id, None): {0}}
    assert request_id in executor._response_channel.result_wait_queues
    with pytest.raises(ValueError, match="already in use"):
        executor.executor_request_queue.enqueue_request(_request(disagg_request_id=request_id))

    other._do_terminate_request(second)
    exchange_releases()
    executor._gather_and_publish_responses([])
    if gather_all:
        other._gather_and_publish_responses([])
        assert request_id not in other._response_channel.result_wait_queues
    assert executor._cp_retired_request_ids == {}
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
    exchange_releases()
    executor._gather_and_publish_responses([])
    if gather_all:
        other._gather_and_publish_responses([])
    assert request_id in executor._response_channel.result_wait_queues
    with pytest.raises(ValueError, match="already in use"):
        executor.executor_request_queue.enqueue_request(_request(disagg_request_id=request_id))

    other._do_terminate_request(next_second)
    exchange_releases()
    executor._gather_and_publish_responses([])
    if gather_all:
        other._gather_and_publish_responses([])
        assert request_id not in other._response_channel.result_wait_queues
    assert request_id not in executor._response_channel.result_wait_queues
    assert (
        executor.executor_request_queue.enqueue_request(_request(disagg_request_id=request_id))
        == request_id
    )
    assert executor._pending_request_id_releases == []
    assert executor._cp_retired_request_ids == {}
    for engine in (executor, other):
        engine.dist.cp_allgather.assert_not_called()
    assert [
        [row[4] for name, row in group.rank(rank).calls if name == "cp_allgather_int64"]
        for rank in (0, 1)
    ] == [[1, 0, 1, 0], [0, 1, 0, 1]]


def test_cancel_uses_request_id_when_client_id_is_absent(executor: PyExecutor) -> None:
    executor.waiting_queue.add_request(RequestQueueItem(7, _request(client_id=None)))
    executor.canceled_req_ids = [7]
    executor._cancel_queued_requests(executor.waiting_queue)
    (response,) = _results(executor, 7)
    assert response.client_id == response.request_id == 7


@pytest.mark.parametrize(
    "make_queue",
    [
        FCFSWaitingQueue,
        PriorityWaitingQueue,
        _aging_queue,
        lambda: GenAdmissionWaitingQueue(GenAdmissionConfig(ttft_percentile=100.0)),
    ],
    ids=["fcfs", "priority", "aging", "gen-admission"],
)
def test_activation_winner_stays_on_existing_cancel_path(
    executor: PyExecutor,
    make_queue: Callable[[], WaitingQueue],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An active cancel held across fetches (a deferred connector load) walks no queue,
    and a queued request cancelled meanwhile is still answered."""
    queue = executor.waiting_queue = make_queue()
    queue.add_request(RequestQueueItem(1, _request()))
    activated = queue.pop_request()
    active = executor_request_to_llm_request(
        activated.id, activated.request, child_req_ids=[], exclude_last_generation_logits=False
    )
    executor.active_requests = [active]
    queue.add_requests(
        [RequestQueueItem(i, _request(priority=(i - 10) / 10)) for i in range(10, 14)]
    )
    backlog = [item.id for item in queue]
    executor.canceled_req_ids = [1]
    walks = []
    queue_iter = type(queue).__iter__
    monkeypatch.setattr(type(queue), "__iter__", lambda q: walks.append("queue") or queue_iter(q))
    _record_container_walks(queue, walks)
    _record_container_walks(queue.queued_load, walks)
    state = dict(vars(queue))
    for _ in range(2):
        executor._cancel_queued_requests(queue)
        queue.remove_by_ids({1})
    # Neither the queue, its backing containers nor its id index was walked,
    # and no removal rebuilt them.
    assert walks == []
    assert all(vars(queue)[name] is value for name, value in state.items())

    queue.add_request(RequestQueueItem(20, _request()))
    executor.canceled_req_ids.append(20)
    executor._cancel_queued_requests(queue)

    (response,) = _results(executor, 20)
    assert response.result.finish_reasons == [FinishReason.CANCELLED]
    monkeypatch.undo()
    assert [item.id for item in queue] == backlog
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
    assert isinstance(executor.dist, SimpleNamespace)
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
