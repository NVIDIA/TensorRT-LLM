# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Response publication and allocation lifetime across independent transfer owners."""

__extra_import_path__ = ["."]

from copy import deepcopy
from types import MethodType, SimpleNamespace
from typing import NamedTuple
from unittest.mock import Mock

import pytest
from coordinator_harness import CoordinatorHarness

from tensorrt_llm._torch.disaggregation.orchestration.coordinator import NoopDisaggCoordinator
from tensorrt_llm._torch.disaggregation.orchestration.pp_termination import (
    DisaggPPTerminationHandler,
)
from tensorrt_llm._torch.disaggregation.orchestration.transfer_manager import AsyncTransferManager
from tensorrt_llm._torch.pyexecutor.disagg_adapter import (
    PyExecutorEffects,
    PyExecutorRequestRegistry,
)
from tensorrt_llm._torch.pyexecutor.executor_request_queue import (
    REQUEST_ID_RETIREMENT_VOTE_REQUEST_ID,
    ExecutorRequestQueue,
    RequestQueueItem,
)
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.llm_request import (
    LlmRequest,
    LlmRequestType,
    LlmResponse,
    executor_request_to_llm_request,
)
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm._torch.pyexecutor.request_delivery import ResponseChannel
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm.bindings import LlmRequestState
from tensorrt_llm.bindings import executor as trtllm
from tensorrt_llm.bindings.internal.batch_manager import ReqIdsSet

pytestmark = pytest.mark.cpu_only


class _ExecutorMocks(NamedTuple):
    resource_manager: Mock
    kv_cache_manager: Mock
    sampler: Mock
    enqueue_responses: Mock
    release_multimodal_resources: Mock


def _executor() -> tuple[PyExecutor, _ExecutorMocks]:
    mocks = _ExecutorMocks(
        resource_manager=Mock(),
        kv_cache_manager=Mock(),
        sampler=Mock(),
        enqueue_responses=Mock(),
        release_multimodal_resources=Mock(),
    )
    executor = object.__new__(PyExecutor)
    executor.enable_attention_dp = False
    executor._is_kv_manager_v2 = True
    executor.kv_cache_manager = mocks.kv_cache_manager
    mocks.kv_cache_manager.is_preemption_pending.return_value = False
    executor.kv_cache_transceiver = None
    executor.kv_connector_manager = None
    executor.async_transfer_manager = None
    executor._disagg_coordinator = NoopDisaggCoordinator()
    executor._disagg_pp_termination_handler = None
    executor._pending_recompute_pause_ids = set()
    executor._pending_transfer_responses = []
    executor._pending_response_terminations = []
    executor._pending_request_id_releases = []
    executor._cp_ready_request_id_releases = []
    executor._cp_retired_request_ids = {}
    executor._overlap_request_id_holds = {}
    executor._overlap_deferred_request_id_releases = {}
    executor.executor_request_queue = Mock(spec=["release_request_id"])
    executor._prefetched_request_ids = set()
    executor.inflight_req_ids = ReqIdsSet()
    executor.sampler = mocks.sampler
    executor.resource_manager = mocks.resource_manager
    executor.model_engine = None
    executor.draft_model_engine = None
    executor._release_multimodal_resources = mocks.release_multimodal_resources
    executor.gather_all_responses = False
    executor.dist = SimpleNamespace(rank=0, pp_size=1, cp_size=1, world_size=1)
    executor._response_channel = ResponseChannel()
    executor.active_requests = []
    executor.canceled_req_ids = []
    executor._enqueue_responses = mocks.enqueue_responses
    return executor, mocks


def _request() -> LlmRequest:
    return executor_request_to_llm_request(
        1, trtllm.Request(input_token_ids=[1, 2], max_tokens=8), [], False
    )


def _reserve_route_id(executor: PyExecutor, request_id: int) -> None:
    """Use the real admission reservation before testing route retirement."""
    queue = ExecutorRequestQueue(executor.dist, 8, False, 0.0)
    assert (
        queue.enqueue_request(
            trtllm.Request(input_token_ids=[1, 2], max_tokens=8, disagg_request_id=request_id)
        )
        == request_id
    )
    assert queue.request_queue.get_nowait().id == request_id
    executor.executor_request_queue = queue


@pytest.mark.parametrize("first_owner", ["connector", "transceiver"])
def test_both_transfer_owners_finish_before_publication(first_owner: str) -> None:
    """Independent owners publish one native final result before releasing routing."""
    executor, mocks = _executor()
    harness = CoordinatorHarness()
    executor.active_requests = harness.active
    executor.async_transfer_manager = harness.transfers
    executor.kv_cache_transceiver = harness.transceiver
    executor._disagg_coordinator = harness.coordinator
    harness.coordinator._effects = PyExecutorEffects(executor)
    harness.coordinator._registry = PyExecutorRequestRegistry(executor)
    executor.perf_manager = Mock(enabled=False)
    executor.force_terminate_ctx_for_partial_reuse = False
    mocks.kv_cache_manager.has_pending_preemption.return_value = False
    executor.kv_connector_manager = Mock(
        capacity_only=False,
        has_pending_load=Mock(return_value=False),
        defer_load_termination=Mock(return_value=False),
    )
    context_params = trtllm.ContextPhaseParams([4], 1, bytes([0, 1]), None, 0, "context-endpoint")
    opaque_state = context_params.opaque_state
    assert opaque_state is not None
    request = LlmRequest(
        request_id=1,
        input_tokens=[1, 2],
        max_new_tokens=1,
        sampling_config=trtllm.SamplingConfig(1),
        is_streaming=False,
        llm_request_type=LlmRequestType.LLMREQUEST_TYPE_CONTEXT_ONLY,
        context_phase_params=context_params,
    )
    request.state = LlmRequestState.GENERATION_IN_PROGRESS
    request.add_new_tokens([4])
    create_response = Mock(wraps=request.create_response)
    request.create_response = create_response
    executor.active_requests.append(request)
    channel = executor._response_channel
    result_queue = Mock()
    channel.register([1], result_queue)
    release_route = Mock(wraps=channel.release)
    channel.release = release_route
    harness.coordinator.send_completed_context([request])
    harness.transfers.start_transfer(request)  # independent connector claim

    def publish(responses: list[tuple[int, LlmResponse]]) -> None:
        assert 1 in channel.result_wait_queues
        mocks.resource_manager.free_resources.assert_not_called()
        channel.publish(responses)

    mocks.enqueue_responses.side_effect = publish

    def finish(owner: str) -> None:
        if owner == "transceiver":
            harness.transceiver.finish_send(request)
            harness.coordinator.reap_context_sends(0)
        else:
            executor._release_transfer(request)

    finish(first_owner)
    assert 1 in harness.transfers.requests_in_transfer()
    mocks.resource_manager.free_resources.assert_not_called()
    executor._handle_responses()
    finish("transceiver" if first_owner == "connector" else "connector")
    assert 1 not in harness.transfers.requests_in_transfer()
    assert 1 in executor._response_channel.result_wait_queues
    mocks.resource_manager.free_resources.assert_not_called()

    executor._flush_pending_transfer_responses()
    executor._terminate_request(request)  # repeated terminal callback

    create_response.assert_called_once()
    (response,) = channel.responses[1]
    assert response.result.is_final
    params = response.result.get_result().context_phase_params
    assert params.first_gen_tokens == [4]
    assert params.req_id == 1
    assert params.opaque_state == opaque_state
    assert params.ctx_dp_rank == 0
    assert params.disagg_info_endpoint == "context-endpoint"
    result_queue.put_response.remote.assert_called_once_with(response.client_id, response)
    release_route.assert_called_once_with(1)
    assert 1 not in executor._response_channel.result_wait_queues
    mocks.sampler.release_request.assert_called_once_with(request)
    mocks.resource_manager.free_resources.assert_called_once_with(request)
    mocks.release_multimodal_resources.assert_called_once_with(request)
    harness.kv_cache_manager.unpin_blocks_by_id.assert_called_once_with(1)


@pytest.mark.parametrize("pp_consensus", [False, True])
def test_terminal_release_is_idempotent(pp_consensus: bool) -> None:
    executor, mocks = _executor()
    request = _request()
    executor._response_channel.result_wait_queues[request.py_request_id] = object()
    if pp_consensus:
        executor._disagg_pp_termination_handler = Mock()
    executor._terminate_request(request)
    executor._terminate_request(request)
    if pp_consensus:
        mocks.resource_manager.free_resources.assert_not_called()
        assert request.py_request_id in executor._response_channel.result_wait_queues
        executor._on_disagg_pp_termination(request)
        executor._on_disagg_pp_termination(request)
    executor._terminate_request(request)
    mocks.resource_manager.free_resources.assert_called_once_with(request)
    mocks.sampler.release_request.assert_called_once_with(request)
    mocks.release_multimodal_resources.assert_called_once_with(request)
    assert request.py_request_terminated
    assert not executor._response_channel.result_wait_queues


@pytest.mark.parametrize("cancel_before_reset", [False, True])
def test_recompute_frees_each_allocation_once(cancel_before_reset: bool) -> None:
    executor, mocks = _executor()
    request = _request()
    executor.active_requests.append(request)
    executor._response_channel.result_wait_queues[request.py_request_id] = object()
    batch = ScheduledRequests()
    batch.recompute_paused_requests = [request]
    executor._terminate_recompute_paused_requests(batch)
    if cancel_before_reset:
        request.state = LlmRequestState.GENERATION_COMPLETE
    executor._pause_recompute_paused_requests(batch)
    assert not request.py_request_terminated
    assert request.py_request_id in executor._response_channel.result_wait_queues
    executor._terminate_request(request)
    expected = 1 if cancel_before_reset else 2
    assert mocks.resource_manager.free_resources.call_count == expected
    assert mocks.sampler.release_request.call_count == expected
    executor._terminate_request(request)
    assert mocks.resource_manager.free_resources.call_count == expected


def test_legacy_pause_starts_a_fresh_allocation_lifetime() -> None:
    executor, mocks = _executor()
    executor.max_input_len = 128
    request = _request()
    executor._terminate_request(request)
    executor._pause_requests([request])
    assert not request.py_request_terminated
    assert not request.py_request_resources_released
    assert not request.py_request_termination_requested
    assert not request.py_request_pp_termination_agreed
    executor._terminate_request(request)
    assert mocks.resource_manager.free_resources.call_count == 2


@pytest.mark.parametrize(
    "parked,in_transfer,loading",
    [(False, False, False), (True, False, False), (False, True, False), (False, False, True)],
    ids=["unowned", "preemption", "save", "load"],
)
def test_safe_release_waits_for_each_owner(parked: bool, in_transfer: bool, loading: bool) -> None:
    executor, mocks = _executor()
    request = _request()
    request.state = LlmRequestState.DISAGG_CONTEXT_TRANS_IN_PROGRESS
    mocks.kv_cache_manager.is_preemption_pending.return_value = parked
    transfers = Mock()
    executor.async_transfer_manager = transfers
    transfers.requests_in_transfer.return_value = (
        {request.py_request_id: request} if in_transfer else {}
    )
    connector = Mock()
    executor.kv_connector_manager = connector
    connector.has_pending_load.return_value = loading
    assert executor._can_release_request(request) is (not (parked or in_transfer or loading))


@pytest.mark.parametrize("owner", ["load", "save"])
def test_pp_consensus_does_not_override_a_remaining_owner(owner: str) -> None:
    executor, mocks = _executor()
    request = _request()
    handler = Mock()
    executor._disagg_pp_termination_handler = handler
    executor._response_channel.result_wait_queues[request.py_request_id] = object()
    connector = Mock()
    transfers = Mock()
    if owner == "load":
        executor.kv_connector_manager = connector
        connector.has_pending_load.return_value = True
        connector.defer_load_termination.return_value = True
    else:
        executor.async_transfer_manager = transfers
        transfers.requests_in_transfer.return_value = {request.py_request_id: request}

    executor._on_disagg_pp_termination(request)
    mocks.resource_manager.free_resources.assert_not_called()
    assert request.py_request_id in executor._response_channel.result_wait_queues
    if owner == "load":
        connector.has_pending_load.return_value = False
        connector.defer_load_termination.return_value = False
    else:
        transfers.requests_in_transfer.return_value = {}
    executor._terminate_request(request)
    handler.terminate.assert_not_called()
    mocks.resource_manager.free_resources.assert_called_once_with(request)
    assert request.py_request_pp_termination_agreed


def test_connector_only_save_retries_deferred_teardown() -> None:
    executor, mocks = _executor()
    mocks.resource_manager.resource_managers = {}
    transfers = AsyncTransferManager(mocks.resource_manager, should_store_blocks=False)
    executor.async_transfer_manager = transfers
    request = _request()
    transfers.start_transfer(request)
    executor._terminate_request(request)
    mocks.resource_manager.free_resources.assert_not_called()

    executor._release_transfer(request)

    mocks.resource_manager.free_resources.assert_called_once_with(request)
    assert request.py_request_terminated
    assert not transfers.requests_in_transfer()


def test_pp_recompute_requires_new_termination_consensus() -> None:
    executor, mocks = _executor()
    request = _request()
    executor.active_requests = [request]
    handler = executor._disagg_pp_termination_handler = Mock()
    batch = ScheduledRequests()
    batch.recompute_paused_requests = [request]

    executor._terminate_recompute_paused_requests(batch)
    handler.terminate.assert_called_once_with(request)
    executor._on_disagg_pp_termination(request)

    assert not request.py_request_pp_termination_agreed
    assert not request.py_request_resources_released
    assert not request.py_request_terminated
    assert not request.py_request_termination_requested
    assert not executor._pending_recompute_pause_ids
    mocks.resource_manager.free_resources.assert_called_once_with(request)

    executor._terminate_request(request)
    assert handler.terminate.call_count == 2
    mocks.resource_manager.free_resources.assert_called_once_with(request)
    executor._on_disagg_pp_termination(request)
    assert mocks.resource_manager.free_resources.call_count == 2
    assert request.py_request_terminated


def test_pp_ring_releases_a_delayed_owner_without_another_consensus() -> None:
    mailboxes = [[], []]
    sends = []

    def dist(rank: int) -> SimpleNamespace:
        def send(payload: dict, dest: int, tag: object) -> Mock:
            sends.append((rank, dest, tag))
            mailboxes[dest].append(deepcopy(payload))
            return Mock()

        return SimpleNamespace(
            rank=rank,
            pp_rank=rank,
            pp_size=2,
            world_size=2,
            is_first_pp_rank=rank == 0,
            is_last_pp_rank=rank == 1,
            prev_pp_rank=1 - rank,
            next_pp_rank=1 - rank,
            isend_object=send,
            recv_object=lambda src, tag: mailboxes[rank].pop(0),
        )

    ranks = [_executor(), _executor()]
    requests = [_request(), _request()]
    handlers = []
    for rank, ((executor, mocks), request) in enumerate(zip(ranks, requests)):
        executor.dist = dist(rank)
        if rank == 0:
            _reserve_route_id(executor, request.py_request_id)
        handler = DisaggPPTerminationHandler(executor.dist, executor._on_disagg_pp_termination)
        handlers.append(handler)
        executor._disagg_pp_termination_handler = handler
        executor._response_channel.result_wait_queues[request.py_request_id] = object()
        executor._terminate_request(request)
        handler.terminate_pending_requests()

    # A response staged after both votes retains routing, but not the PP allocation.
    response = SimpleNamespace(result=SimpleNamespace())
    root, root_mocks = ranks[0]
    _, peer_mocks = ranks[1]
    root._pending_transfer_responses = [(requests[0].py_request_id, response)]
    for handler in handlers:
        handler.terminate_pending_requests()
    root_mocks.resource_manager.free_resources.assert_called_once_with(requests[0])
    peer_mocks.resource_manager.free_resources.assert_called_once_with(requests[1])
    root_mocks.release_multimodal_resources.assert_not_called()
    assert requests[0].py_request_resources_released
    assert not requests[0].py_request_terminated
    result_queue = root._response_channel.result_wait_queues[requests[0].py_request_id]

    def publish(responses: list[tuple[int, SimpleNamespace]]) -> None:
        root_mocks.resource_manager.free_resources.assert_called_once_with(requests[0])
        root_mocks.release_multimodal_resources.assert_not_called()
        assert not requests[0].py_request_terminated
        assert root._response_channel.result_wait_queues[requests[0].py_request_id] is result_queue

    root_mocks.enqueue_responses.side_effect = publish
    root._flush_pending_transfer_responses()
    root_mocks.enqueue_responses.assert_called_once_with([(requests[0].py_request_id, response)])

    assert len(sends) == 4
    assert requests[0].py_request_id in root._response_channel.result_wait_queues
    executors = [pair[0] for pair in ranks]
    releases_by_rank = [list(executor._pending_request_id_releases) for executor in executors]
    assert releases_by_rank == [[(request.py_request_id, None)] for request in requests]
    for executor in executors:
        executor.dist.allgather = Mock(return_value=releases_by_rank)
        executor._handle_special_queue_items(
            [RequestQueueItem(REQUEST_ID_RETIREMENT_VOTE_REQUEST_ID)]
        )
    assert requests[0].py_request_id not in root._response_channel.result_wait_queues
    for (executor, mocks), request, handler in zip(ranks, requests, handlers):
        mocks.resource_manager.free_resources.assert_called_once_with(request)
        mocks.release_multimodal_resources.assert_called_once_with(request)
        assert handler._pending_termination == {}
        assert request.py_request_pp_termination_agreed
        assert request.py_request_terminated


@pytest.mark.parametrize("attention_dp", [False, True], ids=["immediate", "adp-deferred"])
def test_failed_preemption_victim_terminates_after_connector_save(attention_dp: bool) -> None:
    """A failed victim must retain terminal intent until response publication."""
    executor, mocks = _executor()
    executor.enable_attention_dp = attention_dp
    executor.dist = SimpleNamespace(
        rank=0, pp_size=1, cp_size=1, world_size=2 if attention_dp else 1
    )
    executor._kv_connector_failed = False
    request = _request()
    request_id = request.py_request_id
    _reserve_route_id(executor, request_id)
    executor.active_requests = [request]
    executor._fatal_error = None
    executor._wait_for_model_engine_input_copy = Mock()
    model = Mock(spec=["release_request_state"])
    executor.model_engine = SimpleNamespace(model=model)
    executor.force_terminate_ctx_for_partial_reuse = False
    mocks.resource_manager.resource_managers = {}
    transfers = AsyncTransferManager(mocks.resource_manager, should_store_blocks=False)
    executor.async_transfer_manager = transfers
    request.state = LlmRequestState.DISAGG_CONTEXT_TRANS_IN_PROGRESS
    manager = mocks.kv_cache_manager
    manager._pending_preemption = {request_id: request}
    manager.is_preemption_pending = MethodType(KVCacheManagerV2.is_preemption_pending, manager)
    manager.try_complete_preemption = MethodType(KVCacheManagerV2.try_complete_preemption, manager)
    connector = executor.kv_connector_manager = Mock()
    connector.capacity_only = False
    # DMA has settled; the executor has not yet processed the preemption completion.
    connector.get_pending_transfer_requests.return_value = {}
    connector.has_pending_transfers.return_value = False
    connector.defer_load_termination.return_value = False
    connector.has_pending_load.return_value = False
    connector.take_finished_load_terminations.return_value = []
    connector.pop_failed_async_loads.return_value = []
    connector.get_finished.return_value = [request]
    pause = Mock(wraps=executor._pause_recompute_request)
    executor._pause_recompute_request = pause
    channel = executor._response_channel
    result_queue = Mock()
    channel.register([request_id], result_queue)
    channel.release = Mock(wraps=channel.release)
    mocks.enqueue_responses.side_effect = channel.publish

    executor._handle_errors("failed during save", charge_budget=False)

    if attention_dp:
        assert not channel.responses
        (pending,) = executor._pending_transfer_responses
        pending_id, response = pending
        assert pending_id == request_id
        mocks.enqueue_responses.assert_not_called()
    else:
        (response,) = channel.responses[request_id]
    assert response.error_msg == "failed during save"
    assert not executor.active_requests
    assert request_id in channel.result_wait_queues
    mocks.resource_manager.free_resources.assert_not_called()
    channel.release.assert_not_called()

    executor._kv_connector_terminate_requests(synchronize=False)

    pause.assert_not_called()
    if attention_dp:
        assert not request.py_request_terminated
        assert request_id in channel.result_wait_queues
        mocks.resource_manager.free_resources.assert_not_called()
        channel.release.assert_not_called()
        executor._flush_pending_transfer_responses()
    assert request.py_request_terminated
    assert request_id not in channel.result_wait_queues

    connector.get_finished.return_value = []
    executor._kv_connector_terminate_requests(synchronize=False)
    executor._terminate_request(request)

    pause.assert_not_called()
    assert request.state == LlmRequestState.GENERATION_COMPLETE
    assert request.py_request_terminated
    assert not manager._pending_preemption
    assert not transfers.requests_in_transfer()
    assert request_id not in channel.result_wait_queues
    channel.release.assert_called_once_with(request_id)
    mocks.sampler.release_request.assert_called_once_with(request)
    mocks.resource_manager.free_resources.assert_called_once_with(request)
    mocks.release_multimodal_resources.assert_called_once_with(request)
    model.release_request_state.assert_called_once_with(request_id)
    assert channel.responses[request_id] == [response]
    result_queue.put_response.remote.assert_called_once_with(request.py_client_id, response)
    mocks.enqueue_responses.assert_called_once_with([(request_id, response)])
