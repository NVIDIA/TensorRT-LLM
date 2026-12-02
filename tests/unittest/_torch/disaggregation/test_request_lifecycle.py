# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Response publication and allocation lifetime across independent transfer owners."""

from copy import deepcopy
from types import SimpleNamespace
from typing import NamedTuple
from unittest.mock import Mock

import pytest
from coordinator_harness import CoordinatorHarness, TransferRequest

from tensorrt_llm._torch.disaggregation.orchestration.coordinator import NoopDisaggCoordinator
from tensorrt_llm._torch.disaggregation.orchestration.pp_termination import (
    DisaggPPTerminationHandler,
)
from tensorrt_llm._torch.pyexecutor.disagg_adapter import (
    PyExecutorEffects,
    PyExecutorRequestRegistry,
)
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, executor_request_to_llm_request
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
    executor._prefetched_request_ids = set()
    executor.inflight_req_ids = ReqIdsSet()
    executor.sampler = mocks.sampler
    executor.resource_manager = mocks.resource_manager
    executor.model_engine = None
    executor.draft_model_engine = None
    executor._release_multimodal_resources = mocks.release_multimodal_resources
    executor.gather_all_responses = False
    executor.dist = SimpleNamespace(rank=0)
    executor._response_channel = ResponseChannel()
    executor.active_requests = []
    executor.canceled_req_ids = []
    executor._enqueue_responses = mocks.enqueue_responses
    return executor, mocks


def _request() -> LlmRequest:
    return executor_request_to_llm_request(
        1, trtllm.Request(input_token_ids=[1, 2], max_tokens=8), [], False
    )


@pytest.mark.parametrize("first_owner", ["connector", "transceiver"])
def test_both_transfer_owners_finish_before_publication(first_owner: str) -> None:
    """The second completion must not remove routing for the first staged response."""
    executor, mocks = _executor()
    harness = CoordinatorHarness()
    executor.active_requests = harness.active
    executor.async_transfer_manager = harness.transfers
    executor.kv_cache_transceiver = harness.transceiver
    executor._disagg_coordinator = harness.coordinator
    harness.coordinator._effects = PyExecutorEffects(executor)
    harness.coordinator._registry = PyExecutorRequestRegistry(executor)
    response = SimpleNamespace(result=SimpleNamespace())
    request = TransferRequest(1, is_dummy_request=False)
    request.create_response = Mock(side_effect=[response, None])
    executor.active_requests.append(request)
    executor._response_channel.result_wait_queues[1] = object()
    harness.send(request)
    harness.transfers.start_transfer(request)  # independent connector claim
    delivered = []

    def publish(responses: list[tuple[int, SimpleNamespace]]) -> None:
        assert 1 in executor._response_channel.result_wait_queues
        mocks.resource_manager.free_resources.assert_not_called()
        delivered.extend(responses)

    mocks.enqueue_responses.side_effect = publish

    def finish(owner: str) -> None:
        if owner == "transceiver":
            harness.transceiver.finish_send(request)
            harness.coordinator.reap_context_sends(0)
        else:
            executor._release_transfer(request)

    finish(first_owner)
    assert harness.in_transfer(request)
    mocks.resource_manager.free_resources.assert_not_called()
    finish("transceiver" if first_owner == "connector" else "connector")
    assert not harness.in_transfer(request)
    assert 1 in executor._response_channel.result_wait_queues
    mocks.resource_manager.free_resources.assert_not_called()

    executor._flush_pending_transfer_responses()
    executor._terminate_request(request)  # repeated terminal callback

    assert delivered == [(1, response)]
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
        handler = DisaggPPTerminationHandler(executor.dist, executor._on_disagg_pp_termination)
        handlers.append(handler)
        executor._disagg_pp_termination_handler = handler
        executor._response_channel.result_wait_queues[request.py_request_id] = object()
        executor._terminate_request(request)
        handler.terminate_pending_requests()

    # Both ranks voted, but rank 0 must still publish its response before freeing.
    response = SimpleNamespace(result=SimpleNamespace())
    root, root_mocks = ranks[0]
    _, peer_mocks = ranks[1]
    root._pending_transfer_responses = [(requests[0].py_request_id, response)]
    for handler in handlers:
        handler.terminate_pending_requests()
    root_mocks.resource_manager.free_resources.assert_not_called()
    peer_mocks.resource_manager.free_resources.assert_called_once_with(requests[1])
    root._flush_pending_transfer_responses()
    root_mocks.enqueue_responses.assert_called_once_with([(requests[0].py_request_id, response)])

    assert len(sends) == 4
    for (executor, mocks), request, handler in zip(ranks, requests, handlers):
        mocks.resource_manager.free_resources.assert_called_once_with(request)
        assert handler._pending_termination == {}
        assert request.py_request_pp_termination_agreed
