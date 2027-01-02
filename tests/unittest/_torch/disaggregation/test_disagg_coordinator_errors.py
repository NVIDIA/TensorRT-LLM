# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Transfer error handling of the coordinator: the rank-local check, the ADP
vote and the poison consensus.

Single-rank cases run one ``CoordinatorHarness``; multi-rank cases run one per
rank over a ``FakeDistGroup`` and pin what each rank exchanges and what it
then asks its executor to do.
"""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from coordinator_harness import CoordinatorHarness, TransferRequest
from fake_dist import FakeDistGroup
from fake_kv_cache_transceiver import FakeKvCacheTransceiver

from tensorrt_llm._torch.disaggregation.orchestration.coordinator import DisaggTransferCoordinator
from tensorrt_llm._torch.disaggregation.orchestration.transfer_manager import AsyncTransferManager
from tensorrt_llm._torch.pyexecutor.disagg_adapter import (
    PyExecutorEffects,
    PyExecutorRequestRegistry,
)
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, SamplingConfig
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm._torch.pyexecutor.request_delivery import ResponseChannel
from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManagerType
from tensorrt_llm._torch.pyexecutor.scheduler.scheduler import ScheduledRequests
from tensorrt_llm.bindings import LlmRequestState
from tensorrt_llm.bindings.internal.batch_manager import LlmRequestType

pytestmark = pytest.mark.cpu_only

_POISON_MSG = "Disagg KV cache transfer buffer is poisoned; process restart is required"
_VOTE_MSG = "Disagg KV cache transfer error"


def _failed_gen(rid: int, **overrides) -> TransferRequest:
    return TransferRequest(
        rid, is_context_only_request=False, state=LlmRequestState.DISAGG_TRANS_ERROR, **overrides
    )


def _running_gen(rid: int, **overrides) -> TransferRequest:
    return TransferRequest(
        rid,
        is_context_only_request=False,
        state=LlmRequestState.GENERATION_IN_PROGRESS,
        **overrides,
    )


def _single_rank(world_size: int = 1, **kwargs) -> CoordinatorHarness:
    """One harness on rank 0 of a world; its dist records but never blocks."""
    return CoordinatorHarness(dist=FakeDistGroup(world_size, world_size).rank(0), **kwargs)


def _ranks(group: FakeDistGroup, **kwargs) -> list:
    return [CoordinatorHarness(dist=group.rank(rank), **kwargs) for rank in range(group.world_size)]


def _vote(error_ids=(), blocked_ids=()) -> tuple:
    return "tp_allgather", {"error_ids": list(error_ids), "blocked_ids": list(blocked_ids)}


# -- rank-local check --------------------------------------------------------


def test_rank_local_check_fails_failed_requests_and_names_the_kind() -> None:
    h = _single_rank()
    failed, running = _failed_gen(1), _running_gen(2)
    h.active.extend([failed, running])

    h.coordinator._check_transfer_errors("generation requests")

    assert h.effects.failed == [
        ("Error in kv cache transfer for generation requests", [failed], False)
    ]
    assert h.dist.calls == []


def test_rank_local_check_defers_to_the_vote_under_multi_rank_adp() -> None:
    """Failing here would enter the executor's response collective from one
    rank; the loop-top vote fails replicas on every rank together instead."""
    h = _single_rank(world_size=2, enable_attention_dp=True)
    h.active.append(_failed_gen(1))

    h.coordinator._check_transfer_errors("context requests")

    assert h.effects.failed == []
    assert h.dist.calls == []


def test_rank_local_check_handles_errors_on_a_single_adp_rank() -> None:
    h = _single_rank(enable_attention_dp=True)
    failed = _failed_gen(1)
    h.active.append(failed)

    h.coordinator._check_transfer_errors("generation requests")

    assert [requests for _, requests, _ in h.effects.failed] == [[failed]]


def test_user_cancelled_failed_requests_are_left_to_the_cancel_path() -> None:
    h = _single_rank()
    h.active.append(_failed_gen(1))
    h.registry.canceled = [1]

    h.coordinator._check_transfer_errors("generation requests")

    assert h.effects.failed == []


def test_failed_context_send_waits_until_every_transfer_owner_released_it() -> None:
    """The KV connector may still hold the request's blocks when its send
    fails. The reap releases only the transceiver's claim, and its own error
    check must leave the request alone while the connector's claim stands;
    the error is applied once the last owner lets go, and the blocks and the
    error are each applied exactly once after that."""
    h = _single_rank()
    failed = TransferRequest(7)
    h.active.append(failed)
    h.send(failed)
    h.transfers.start_transfer(failed)  # the connector's claim
    h.transceiver.finish_send(failed, outcome="error")

    h.coordinator.reap_context_sends(0)

    assert failed.state == LlmRequestState.DISAGG_TRANS_ERROR
    assert h.in_transfer(failed)
    assert h.active == [failed]
    assert h.effects.failed == []
    h.kv_cache_manager.unpin_blocks_by_id.assert_not_called()

    h.coordinator.release_transfer(failed)  # the connector lets go
    h.coordinator._check_transfer_errors("context requests")

    assert not h.in_transfer(failed)
    h.kv_cache_manager.unpin_blocks_by_id.assert_called_once_with(7)
    assert h.effects.failed == [
        ("Error in kv cache transfer for context requests", [failed], False)
    ]

    # A stray extra release finds no claim to drop, and once the executor's
    # error path has removed the request a further check has nothing to fail.
    h.coordinator.release_transfer(failed)
    h.active.remove(failed)
    h.coordinator._check_transfer_errors("context requests")

    h.kv_cache_manager.unpin_blocks_by_id.assert_called_once_with(7)
    assert len(h.effects.failed) == 1


# -- synced handler outside the ADP vote -------------------------------------


def test_synced_handler_leaves_rank_local_errors_to_the_reaps_outside_adp() -> None:
    """Without multi-rank ADP the reaps already failed what they could; the
    loop-top pass only applies context failures reported after release."""
    h = _single_rank(world_size=2)
    h.active.append(_failed_gen(1))

    h.coordinator.handle_errors_synced()

    assert h.effects.failed == []
    assert h.dist.calls == []


def test_context_failure_reported_after_release_is_applied_at_the_synced_pass() -> None:
    """An error id the transfer manager no longer knows is parked by the reap;
    the next loop-top pass flips the request to the error state and fails it
    as a context request."""
    h = _single_rank()
    late = TransferRequest(9)
    h.active.append(late)
    status = SimpleNamespace(completed_request_ids=[], error_request_ids=[9])
    h.transceiver.check_context_transfer_status = lambda at_least, mark_complete=False: status

    h.coordinator.reap_context_sends(0)
    assert h.effects.failed == []

    h.coordinator.handle_errors_synced()

    assert late.state == LlmRequestState.DISAGG_TRANS_ERROR
    assert h.effects.failed == [("Error in kv cache transfer for context requests", [late], False)]


# -- ADP vote ----------------------------------------------------------------


def test_peer_error_fails_the_local_replica_and_spares_unrelated_requests() -> None:
    group = FakeDistGroup(world_size=2, tp_size=2)
    ranks = _ranks(group, enable_attention_dp=True)
    replica, unrelated, failed = _running_gen(7), _running_gen(8), _failed_gen(7)
    ranks[0].active.extend([replica, unrelated])
    ranks[1].active.append(failed)

    group.run(lambda rank: ranks[rank].coordinator.handle_errors_synced())

    assert ranks[0].dist.calls == [_vote()]
    assert ranks[1].dist.calls == [_vote(error_ids=[7])]
    assert ranks[0].effects.failed == [(_VOTE_MSG, [replica], False)]
    assert ranks[1].effects.failed == [(_VOTE_MSG, [failed], False)]


def test_every_rank_votes_even_when_no_rank_has_errors() -> None:
    group = FakeDistGroup(world_size=2, tp_size=2)
    ranks = _ranks(group, enable_attention_dp=True)
    for h in ranks:
        h.active.append(_running_gen(1))

    flush_required = group.run(lambda rank: ranks[rank].coordinator.handle_errors_synced())

    assert flush_required == [False, False]
    assert [h.dist.calls for h in ranks] == [[_vote()], [_vote()]]
    assert [h.effects.failed for h in ranks] == [[], []]


def test_peer_error_without_a_local_replica_still_enters_the_error_path() -> None:
    """The executor's error path runs a response collective; a rank with no
    matching request enters it with an empty list rather than skipping it."""
    group = FakeDistGroup(world_size=2, tp_size=2)
    ranks = _ranks(group, enable_attention_dp=True)
    ranks[0].active.append(_running_gen(8))
    ranks[1].active.append(_failed_gen(7))

    flush_required = group.run(lambda rank: ranks[rank].coordinator.handle_errors_synced())

    assert flush_required == [True, True]
    assert ranks[0].effects.failed == [(_VOTE_MSG, [], False)]
    assert [requests for _, requests, _ in ranks[1].effects.failed] == [[ranks[1].active[0]]]


def test_child_requests_vote_and_fail_by_parent_id() -> None:
    group = FakeDistGroup(world_size=2, tp_size=2)
    ranks = _ranks(group, enable_attention_dp=True)
    child = _running_gen(101, is_child=True, parent_request_id=9)
    ranks[0].active.append(child)
    ranks[1].active.append(_failed_gen(9))

    group.run(lambda rank: ranks[rank].coordinator.handle_errors_synced())

    assert ranks[1].dist.calls == [_vote(error_ids=[9])]
    assert ranks[0].effects.failed == [(_VOTE_MSG, [child], False)]


@pytest.mark.parametrize("blocker", ["user_cancelled", "context_send_still_owned"])
def test_a_locally_blocked_request_vetoes_the_vote_on_every_rank(blocker: str) -> None:
    """Rank 0 cannot clean request 7 yet: the cancel path owns it, or a
    transfer owner still holds its blocks. Its blocked vote keeps every rank,
    including the one that reported the error, from failing 7 this round."""
    group = FakeDistGroup(world_size=2, tp_size=2)
    ranks = _ranks(group, enable_attention_dp=True)
    blocked = TransferRequest(7)
    ranks[0].active.append(blocked)
    if blocker == "user_cancelled":
        ranks[0].registry.canceled = [7]
    else:
        ranks[0].transfers.start_transfer(blocked)
    # The send fails after the transfer started: start_transfer itself moves
    # the request to TRANS_IN_PROGRESS, so the error state must come last.
    blocked.state = LlmRequestState.DISAGG_TRANS_ERROR
    ranks[1].active.append(_failed_gen(7))

    flush_required = group.run(lambda rank: ranks[rank].coordinator.handle_errors_synced())

    assert flush_required == [False, False]
    assert ranks[0].dist.calls == [_vote(error_ids=[7], blocked_ids=[7])]
    assert ranks[1].dist.calls == [_vote(error_ids=[7])]
    assert [h.effects.failed for h in ranks] == [[], []]


@pytest.mark.parametrize("blocker", ["user_cancelled", "context_send_still_owned"])
def test_a_vetoed_error_is_cleaned_up_once_the_blocker_clears(blocker: str) -> None:
    """Continuation of the veto: the round after the blocker clears reaches
    consensus and fails the error once on every rank that still holds it. A
    connector release puts rank 0's request back into the vote; a completed
    user cancel has already taken it out of active, so rank 0 enters the error
    path with nothing local while rank 1 fails its copy. Once the executors
    have removed the failed requests, the next round has nothing to do."""
    group = FakeDistGroup(world_size=2, tp_size=2)
    ranks = _ranks(group, enable_attention_dp=True)
    blocked = TransferRequest(7)
    ranks[0].active.append(blocked)
    if blocker == "user_cancelled":
        ranks[0].registry.canceled = [7]
    else:
        ranks[0].transfers.start_transfer(blocked)
    blocked.state = LlmRequestState.DISAGG_TRANS_ERROR
    failed = _failed_gen(7)
    ranks[1].active.append(failed)

    def vote_round():
        group.run(lambda rank: ranks[rank].coordinator.handle_errors_synced())

    vote_round()  # vetoed
    assert [h.effects.failed for h in ranks] == [[], []]

    if blocker == "user_cancelled":
        # The cancel path finished the request: it is gone from rank 0.
        ranks[0].active.remove(blocked)
        ranks[0].registry.canceled = []
        rank0_round2_vote, rank0_failed = _vote(), [(_VOTE_MSG, [], False)]
    else:
        ranks[0].coordinator.release_transfer(blocked)  # the connector lets go
        rank0_round2_vote, rank0_failed = _vote(error_ids=[7]), [(_VOTE_MSG, [blocked], False)]

    vote_round()  # consensus
    assert ranks[0].dist.calls[-1] == rank0_round2_vote
    assert ranks[1].dist.calls[-1] == _vote(error_ids=[7])
    assert ranks[0].effects.failed == rank0_failed
    assert ranks[1].effects.failed == [(_VOTE_MSG, [failed], False)]

    for h in ranks:  # the executors' error paths removed what they failed
        h.active.clear()
    vote_round()
    assert [h.dist.calls[-1] for h in ranks] == [_vote(), _vote()]
    assert [len(h.effects.failed) for h in ranks] == [len(rank0_failed), 1]


# -- poison consensus --------------------------------------------------------


def test_one_poisoned_rank_takes_the_whole_world_down(inflight_cancel) -> None:
    """Poison is reduced over the world, not the TP group: with TP groups of
    one, rank 0 learns of rank 1's poison only through the world allreduce.
    Both ranks then fail fatally exactly once and skip the vote that would
    otherwise have failed their local error requests."""
    group = FakeDistGroup(world_size=2, tp_size=1)
    ranks = _ranks(group, enable_attention_dp=True, supports_inflight_cancellation=True)
    ranks[1].transceiver.has_poisoned_transfer_buffer = lambda: True
    for h in ranks:
        h.active.append(_failed_gen(1))

    group.run(lambda rank: ranks[rank].coordinator.handle_errors_synced())

    assert [h.dist.calls for h in ranks] == [[("allreduce", 0)], [("allreduce", 1)]]
    assert [h.effects.fatal for h in ranks] == [[_POISON_MSG], [_POISON_MSG]]
    assert [h.effects.failed for h in ranks] == [[], []]


def test_poison_is_only_checked_when_in_flight_cancellation_is_active() -> None:
    group = FakeDistGroup(world_size=2, tp_size=1)
    ranks = _ranks(group, supports_inflight_cancellation=True)
    ranks[1].transceiver.has_poisoned_transfer_buffer = lambda: True

    group.run(lambda rank: ranks[rank].coordinator.handle_errors_synced())

    assert [h.dist.calls for h in ranks] == [[], []]
    assert [h.effects.fatal for h in ranks] == [[], []]


def test_single_rank_poison_needs_no_collective(inflight_cancel) -> None:
    h = _single_rank(supports_inflight_cancellation=True)
    h.transceiver.has_poisoned_transfer_buffer = lambda: True

    h.coordinator.handle_errors_synced()

    assert h.dist.calls == []
    assert h.effects.fatal == [_POISON_MSG]


# -- through the real executor error path ------------------------------------


def _executor_with_real_error_path(
    monkeypatch: pytest.MonkeyPatch,
    *,
    csa2_dist=None,
) -> tuple[PyExecutor, DisaggTransferCoordinator, FakeKvCacheTransceiver]:
    """Bare executor whose ``_handle_errors`` and
    ``_terminate_request`` run for real behind the production adapters, over
    a coordinator on the contract fake transceiver.

    Returns ``(executor, coordinator, transceiver)``.
    """
    monkeypatch.delenv("TRTLLM_DISAGG_BENCHMARK_GEN_ONLY", raising=False)
    monkeypatch.delenv("TRTLLM_DISABLE_KV_CACHE_TRANSFER_OVERLAP", raising=False)
    executor = object.__new__(PyExecutor)
    executor.kv_connector_manager = None
    executor.sampler = Mock(spec=["release_request"])
    executor.active_requests = []
    executor.canceled_req_ids = []
    executor._pending_transfer_responses = []
    executor._pending_response_terminations = []
    executor._fatal_error = None
    executor.is_shutdown = False
    executor.enable_attention_dp = False
    executor.gather_all_responses = False
    executor.dist = csa2_dist or SimpleNamespace(
        rank=0, world_size=1, tp_size=1, pp_size=1, mapping=SimpleNamespace(tp_group=[0])
    )
    executor._response_channel = ResponseChannel()
    executor._disagg_pp_termination_handler = None
    executor._prefetched_request_ids = set()
    executor.resource_manager = Mock(spec=["free_resources"])
    # Request-scoped failures never consult the error budget; make any consult loud.
    executor._error_budget = Mock(spec=[])
    # What the cancel and response passes read besides the above.
    executor.waiting_queue = Mock(spec=["remove_by_ids"])
    executor.perf_manager = Mock()
    executor.model_engine = SimpleNamespace(route_capture=None)
    executor.draft_model_engine = None
    executor.iter_counter = 0
    executor.disable_overlap_scheduler = True
    executor.stream_interval = 1
    executor.force_terminate_ctx_for_partial_reuse = False
    transceiver = FakeKvCacheTransceiver(consumes_transfer_buffer=csa2_dist is None)
    executor.kv_cache_transceiver = transceiver
    kv_cache_manager = Mock(
        spec=["store_blocks_for_reuse", "unpin_blocks_by_id", "is_preemption_pending"]
    )
    kv_cache_manager.is_preemption_pending.return_value = False
    executor.kv_cache_manager = kv_cache_manager
    transfers = AsyncTransferManager(
        SimpleNamespace(resource_managers={ResourceManagerType.KV_CACHE_MANAGER: kv_cache_manager})
    )
    coordinator = DisaggTransferCoordinator(
        transceiver=transceiver,
        transfer_manager=transfers,
        kv_cache_manager=kv_cache_manager,
        dist=executor.dist,
        effects=PyExecutorEffects(executor),
        registry=PyExecutorRequestRegistry(executor),
        enable_attention_dp=False,
        is_kv_manager_v2=csa2_dist is not None,
        check_csa2_schedule=csa2_dist is not None,
        enable_transfer_metrics=csa2_dist is not None,
    )
    executor._disagg_coordinator = coordinator
    return executor, coordinator, transceiver


@pytest.mark.parametrize("outcome", ["complete", "error"])
@pytest.mark.parametrize(
    "early_terminate", [False, pytest.param(True, marks=pytest.mark.post_merge)]
)
@pytest.mark.parametrize("owners", [1, 2])
def test_departed_context_send_frees_resources_once_after_its_last_owner(
    monkeypatch, outcome: str, early_terminate: bool, owners: int
) -> None:
    """A response can remove a context request before its KV send settles.
    An early termination attempt must retain live transfer memory, and final
    settlement must reclaim it even if the send failed or early termination
    was requested. A connector owner delays cleanup until its own release.
    """
    executor, coordinator, transceiver = _executor_with_real_error_path(monkeypatch)
    executor.async_transfer_manager = coordinator._transfers
    executor._is_kv_manager_v2 = not early_terminate
    coordinator._transfers.should_store_blocks = early_terminate
    executor.force_terminate_ctx_for_partial_reuse = early_terminate
    request = TransferRequest(1, is_dummy_request=False)
    coordinator.send_completed_context([request])
    for _ in range(owners - 1):
        coordinator._transfers.start_transfer(request)

    # The response pass has removed the request; an early termination attempt
    # cannot free its blocks while the transfer still owns them.
    executor._terminate_request(request)
    executor.resource_manager.free_resources.assert_not_called()
    transceiver.finish_send(request, outcome=outcome)

    coordinator.reap_context_sends(0)

    if owners > 1:
        executor.resource_manager.free_resources.assert_not_called()
        assert coordinator._transfers.has_any_inflight_requests()
        coordinator.release_transfer(request)

    assert not coordinator._transfers.has_any_inflight_requests()
    executor.resource_manager.free_resources.assert_called_once_with(request)
    assert executor.active_requests == []
    assert executor._response_channel.responses == {}
    assert executor._pending_transfer_responses == []

    coordinator.reap_context_sends(0)
    coordinator.release_transfer(request)
    executor.resource_manager.free_resources.assert_called_once_with(request)


def _receiving_gen(rid: int) -> TransferRequest:
    return TransferRequest(
        rid,
        is_context_only_request=False,
        is_disagg_generation_transmission_in_progress=True,
        py_client_id=100 + rid,
        is_dummy_request=False,
    )


def test_generation_receive_failure_reaches_the_response_queue_through_the_real_error_path(
    monkeypatch,
) -> None:
    """Coordinator, production adapter, real ``_handle_errors``: the failed
    request's error response is enqueued for the consumer, the request leaves
    active_requests with its resources freed, the healthy request is
    untouched, and a later poll changes none of that."""
    executor, coordinator, transceiver = _executor_with_real_error_path(monkeypatch)
    failing, healthy = _receiving_gen(1), _receiving_gen(2)
    executor.active_requests.extend([failing, healthy])
    transceiver.request_and_receive_async(failing)
    transceiver.request_and_receive_async(healthy)
    transceiver.finish_recv(failing, outcome="error")

    coordinator.poll_gen_transfers()

    (response,) = executor._response_channel.responses[1]
    assert (response.request_id, response.client_id) == (1, 101)
    assert response.error_msg == "Error in kv cache transfer for generation requests"
    assert failing.state == LlmRequestState.GENERATION_COMPLETE
    assert executor.active_requests == [healthy]
    executor.resource_manager.free_resources.assert_called_once_with(failing)
    assert healthy.state == LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS
    assert 2 not in executor._response_channel.responses

    coordinator.poll_gen_transfers()
    assert len(executor._response_channel.responses[1]) == 1
    executor.resource_manager.free_resources.assert_called_once_with(failing)

    transceiver.finish_recv(healthy)
    coordinator.poll_gen_transfers()
    assert healthy.state == LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE
    assert executor.active_requests == [healthy]


def _gen_request(rid: int) -> LlmRequest:
    """Real generation-only request: cancellation drives the C++ finish state,
    and the response pass serializes a real result."""
    return LlmRequest(
        request_id=rid,
        max_new_tokens=8,
        input_tokens=list(range(8)),
        sampling_config=SamplingConfig(1),
        is_streaming=False,
        draft_tokens=None,
        llm_request_type=LlmRequestType.LLMREQUEST_TYPE_GENERATION_ONLY,
    )


def _iteration(executor: PyExecutor, coordinator: DisaggTransferCoordinator) -> None:
    """The slice of an executor iteration that settles user cancellations: the
    cancel pass, the transfer poll and the response pass."""
    executor._handle_canceled_requests()
    coordinator.poll_gen_transfers()
    executor._handle_responses()


def test_refused_python_cancel_is_retried_and_settled_through_the_real_response_path(
    monkeypatch,
) -> None:
    """Python transceiver semantics: ``cancel_request`` returning False means a
    task is mid-write and the caller retries next iteration; True means the KV
    may be freed. The refused request stays pending, unfinished and unreleased.
    The accepted retry finishes it; the real response pass answers it once and
    terminates it once, freeing its resources; the other request keeps
    receiving and completes afterwards."""
    executor, coordinator, transceiver = _executor_with_real_error_path(monkeypatch)
    cancelled, kept = _gen_request(1), _gen_request(2)
    for req in (cancelled, kept):
        transceiver.request_and_receive_async(req)
    executor.active_requests.extend([cancelled, kept])
    attempts, immediate_cancel = [], transceiver.cancel_request

    def cancel(request):  # mid-write on the first attempt, then the real cancel
        attempts.append(request.py_request_id)
        return immediate_cancel(request) if len(attempts) > 1 else False

    transceiver.cancel_request = cancel
    executor.canceled_req_ids = [1]

    _iteration(executor, coordinator)  # refused
    assert attempts == [1]
    assert executor.canceled_req_ids == [1]
    assert not cancelled.is_finished
    assert cancelled.state == LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS
    assert executor.active_requests == [cancelled, kept]
    assert executor._response_channel.responses == {}
    executor.resource_manager.free_resources.assert_not_called()

    _iteration(executor, coordinator)  # accepted
    assert attempts == [1, 1]
    assert executor.canceled_req_ids == []
    assert cancelled.is_finished
    assert cancelled.state == LlmRequestState.GENERATION_COMPLETE
    (response,) = executor._response_channel.responses[1]
    assert response.error_msg is None
    assert executor.active_requests == [kept]
    executor.resource_manager.free_resources.assert_called_once_with(cancelled)
    assert kept.state == LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS

    transceiver.finish_recv(kept)
    coordinator.poll_gen_transfers()
    assert kept.state == LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE
    executor.resource_manager.free_resources.assert_called_once_with(cancelled)


def test_cancelling_part_of_a_saturated_receive_batch_settles_only_those_requests(
    monkeypatch,
) -> None:
    """Sixteen generation requests are receiving and the user cancels eight.
    Through the real cancel and response passes each cancelled request is
    cancelled at the transceiver once, finished as CANCELLED, answered once and
    terminated once with its resources freed; the other eight are untouched,
    keep receiving and complete afterwards."""
    executor, coordinator, transceiver = _executor_with_real_error_path(monkeypatch)
    requests = [_gen_request(rid) for rid in range(1, 17)]
    for req in requests:
        transceiver.request_and_receive_async(req)
    executor.active_requests.extend(requests)
    cancelled, kept = requests[:8], requests[8:]
    executor.canceled_req_ids = [req.py_request_id for req in cancelled]

    _iteration(executor, coordinator)

    assert executor.canceled_req_ids == []
    executor.waiting_queue.remove_by_ids.assert_called_once_with(set(range(1, 9)))
    for req in cancelled:
        assert req.is_finished
        assert req.state == LlmRequestState.GENERATION_COMPLETE
        assert transceiver.call_log.count(f"cancel_request:{req.py_request_id}") == 1
        (response,) = executor._response_channel.responses[req.py_request_id]
        assert response.error_msg is None
    assert executor.active_requests == kept
    freed = [call.args[0] for call in executor.resource_manager.free_resources.call_args_list]
    assert freed == cancelled
    for req in kept:
        assert req.state == LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS
        assert f"cancel_request:{req.py_request_id}" not in transceiver.call_log
        assert req.py_request_id not in executor._response_channel.responses

    for req in kept:
        transceiver.finish_recv(req)
    coordinator.poll_gen_transfers()

    assert all(req.state == LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE for req in kept)
    assert transceiver.check_gen_transfer_complete()
    assert len(executor.resource_manager.free_resources.call_args_list) == 8


def test_idle_legacy_gen_timeout_retries_then_frees_once_without_a_model_batch(monkeypatch):
    executor, coordinator, transceiver = _executor_with_real_error_path(monkeypatch)
    transceiver.kv_transfer_timeout_ms = 1000
    timed_out, healthy, user_canceled = (_receiving_gen(i) for i in (1, 2, 3))
    executor.active_requests.extend([timed_out, healthy, user_canceled])
    executor.canceled_req_ids = [3]
    for req in executor.active_requests:
        transceiver.request_and_receive_async(req)
        req.py_kv_transfer_start_time = 0.0 if req is not healthy else 1.5
    monkeypatch.setattr(
        "tensorrt_llm._torch.disaggregation.orchestration.coordinator.time.monotonic",
        lambda: 2.0,
    )
    cancel = transceiver.cancel_request
    # A refused cancel or a cancel that raises is not retirement evidence,
    # and the retries are spaced out: one attempt every second poll.
    transceiver.cancel_request = Mock(side_effect=[False, RuntimeError("retry")])
    coordinator.poll_gen_transfers()  # attempt 1: refused
    assert transceiver.cancel_request.call_count == 1
    executor.resource_manager.free_resources.assert_not_called()
    assert executor.active_requests == [timed_out, healthy, user_canceled]
    assert executor._response_channel.responses == {}
    coordinator.poll_gen_transfers()  # pacing: no attempt
    assert transceiver.cancel_request.call_count == 1
    coordinator.poll_gen_transfers()  # attempt 2: raises
    assert transceiver.cancel_request.call_count == 2
    executor.resource_manager.free_resources.assert_not_called()
    assert executor.active_requests == [timed_out, healthy, user_canceled]
    assert executor._response_channel.responses == {}
    transceiver.cancel_request.side_effect = cancel
    coordinator.poll_gen_transfers()  # pacing: no attempt
    assert transceiver.cancel_request.call_count == 2
    coordinator.poll_gen_transfers()  # attempt 3: succeeds, frees once
    assert transceiver.cancel_request.call_count == 3
    assert executor.active_requests == [healthy, user_canceled]
    executor.resource_manager.free_resources.assert_called_once_with(timed_out)
    assert len(executor._response_channel.responses[1]) == 1
    coordinator.poll_gen_transfers()
    executor.resource_manager.free_resources.assert_called_once_with(timed_out)
    assert (
        2 not in executor._response_channel.responses
        and 3 not in executor._response_channel.responses
    )


def test_csa2_timeout_keeps_kv_until_both_receivers_drain(monkeypatch, clock):
    group = FakeDistGroup(world_size=2, tp_size=2)
    ranks = [_executor_with_real_error_path(monkeypatch, csa2_dist=group.rank(i)) for i in range(2)]
    requests = [_receiving_gen(7) for _ in ranks]
    for (executor, _, transceiver), request in zip(ranks, requests):
        executor.dist.mapping = SimpleNamespace(tp_group=[0, 1])
        executor._is_kv_manager_v2 = True
        executor.kv_cache_manager.has_pending_preemption = Mock(return_value=False)
        executor.active_requests.append(request)
        transceiver.kv_transfer_timeout_ms = 1000
        transceiver.request_and_receive_async(request)
        request.py_kv_transfer_start_time = clock["t"]
    clock["t"] += 2
    requests[1].py_kv_transfer_start_time = clock["t"]

    # The response pass observes the first timeout. The other rank still has a writer.
    ranks[0][1].check_transfer_timeouts()
    assert ranks[0][0]._handle_responses() == []
    peer = ranks[1][2]
    cancel = peer.cancel_request
    peer.cancel_request = Mock(return_value=False)

    def poll(rank):
        coordinator = ranks[rank][1]
        coordinator.poll_gen_transfers()
        coordinator.align_gen_admission_across_cp([], forward_batch=ScheduledRequests())
        coordinator.poll_progress_when_idle(batch_is_empty=True)

    group.run(poll)
    assert requests[1].py_kv_transfer_timed_out
    group.run(poll)  # The peer cannot release its pages yet.
    for (executor, _, _), request in zip(ranks, requests):
        assert executor.active_requests == [request]
        executor.resource_manager.free_resources.assert_not_called()
        assert executor._response_channel.responses == {}

    peer.cancel_request.side_effect = cancel
    group.run(poll)  # Idle retry pacing.
    group.run(poll)  # Both ranks can now retire the receive.
    group.run(poll)  # No duplicate response on the next idle pass.
    for (executor, coordinator, transceiver), request in zip(ranks, requests):
        assert coordinator.transfer_outcomes == (0, 0, 1)
        assert executor.active_requests == []
        executor.resource_manager.free_resources.assert_called_once_with(request)
        assert transceiver.call_log.count("cancel_request:7") == 1
    (response,) = ranks[0][0]._response_channel.responses[7]
    assert response.error_msg == "Request 7 timed out"
    assert ranks[1][0]._response_channel.responses == {}


@pytest.mark.parametrize("disagg_id", [0, None])
def test_csa2_sampling_admits_one_owner_per_wire(monkeypatch, disagg_id):
    group = FakeDistGroup(world_size=2, tp_size=2)
    ranks = [_executor_with_real_error_path(monkeypatch, csa2_dist=group.rank(i)) for i in range(2)]

    def admit(rank):
        executor, coordinator, _ = ranks[rank]
        executor._revert_ctx_alloc = Mock()
        parent, child = (
            TransferRequest(
                i, is_context_only_request=False, state=LlmRequestState.DISAGG_GENERATION_INIT
            )
            for i in (7, 8)
        )
        parent.py_disaggregated_params = child.py_disaggregated_params = SimpleNamespace(
            disagg_request_id=disagg_id, ctx_request_id=42
        )
        child.is_child, child.parent_request_id = True, 7
        parent.child_requests = [child]

        def vote(requests):
            return coordinator.align_gen_admission_across_cp(
                requests, forward_batch=ScheduledRequests()
            )

        # Different proposal order and local readiness must not select different writers.
        assert vote([child, parent] if rank else [parent, child]) == [parent]
        executor._revert_ctx_alloc.assert_called_once_with([child])
        if rank == 0:
            coordinator._started_gen_receives[7] = parent
        assert vote([child]) == []
        # An idle step can leave an activated tail in the tracking table.
        parent.state = LlmRequestState.CONTEXT_INIT
        assert vote([child]) == [child]

    group.run(admit)


@pytest.mark.parametrize("outcome", ["cancel", "error", "complete"])
def test_csa2_timeout_stops_sampling_siblings_but_waits_for_their_fences(
    monkeypatch, clock, outcome
):
    from tensorrt_llm._torch.pyexecutor.llm_request import SequenceGroupState

    group = FakeDistGroup(world_size=2, tp_size=2)
    ranks = [_executor_with_real_error_path(monkeypatch, csa2_dist=group.rank(i)) for i in range(2)]
    ready = Mock()
    ready.query.return_value = False
    for rank, (executor, coordinator, transceiver) in enumerate(ranks):
        executor.dist.mapping = SimpleNamespace(tp_group=[0, 1])
        parent, child = _receiving_gen(7), _receiving_gen(8)
        parent.py_sequence_group = child.py_sequence_group = SequenceGroupState(size=2)
        parent.py_disaggregated_params = child.py_disaggregated_params = SimpleNamespace(
            disagg_request_id=0
        )
        child.is_child, child.parent_request_id = True, 7
        parent.child_requests = [child]
        executor.active_requests.extend([parent, child])
        transceiver.kv_transfer_timeout_ms = 1000
        transceiver.request_and_receive_async(parent)
        if rank == 0:
            child.state = LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS
            coordinator._defer_unready_gen_receives = True
            coordinator._unpublished_gen_receives[8] = (child, ready)
        else:
            # The transport already owns this wire and skipped the duplicate.
            child.state = LlmRequestState.DISAGG_GENERATION_INIT
            child.is_disagg_generation_transmission_in_progress = False
            child.is_disagg_generation_init_state = True

    ranks[0][0].active_requests[0].py_kv_transfer_start_time = clock["t"] - 2
    ranks[0][1].check_transfer_timeouts()
    assert ranks[0][0].active_requests[1].py_kv_transfer_timed_out

    def poll(rank):
        coordinator = ranks[rank][1]
        coordinator.poll_gen_transfers()
        coordinator.align_gen_admission_across_cp([], forward_batch=ScheduledRequests())

    if outcome == "cancel":
        # The writer outlives the first cancel.
        for _, _, transceiver in ranks:
            transceiver.cancel_request = Mock(return_value=False)
        group.run(poll)
    for executor, _, transceiver in ranks:
        parent = executor.active_requests[0]
        # The transport poll shares the timeout with its terminal outcome.
        parent.py_kv_transfer_timed_out = True
        transceiver.finish_recv(parent, outcome)
        if outcome == "cancel":
            transceiver.cancel_request.return_value = True
    group.run(poll)
    for executor, _, _ in ranks:
        assert not executor.active_requests[0].is_disagg_generation_transmission_complete
        assert executor.active_requests[1].py_kv_transfer_timed_out
        executor.resource_manager.free_resources.assert_not_called()
    ready.query.return_value = True
    group.run(poll)
    group.run(poll)
    for executor, coordinator, transceiver in ranks:
        assert "request_and_receive_async:8" not in transceiver.call_log
        assert executor.active_requests == []
        assert executor.resource_manager.free_resources.call_count == 2
        assert coordinator.transfer_outcomes == (0, 0, 1)
    assert len(ranks[0][0]._response_channel.responses[7]) == 1


def test_idle_legacy_gen_timeout_defers_adp_failure_to_existing_error_vote(monkeypatch):
    """Retirement parks the request in DISAGG_TRANS_ERROR and no rank reports
    the failure early; the next loop-head vote fails it on every rank. The
    response pass must then leave the retired request for that vote instead
    of re-cancelling it through the legacy timeout branch, which would fail
    it through the executor's own timeout collective and desync the ADP
    group.
    """
    monkeypatch.delenv("TRTLLM_DISAGG_BENCHMARK_GEN_ONLY", raising=False)
    monkeypatch.delenv("TRTLLM_DISABLE_KV_CACHE_TRANSFER_OVERLAP", raising=False)
    group = FakeDistGroup(world_size=2, tp_size=2)
    ranks = _ranks(group, enable_attention_dp=True, kv_transfer_timeout_ms=1000)
    request = _receiving_gen(7)
    ranks[0].active.append(request)
    ranks[0].transceiver.request_and_receive_async(request)
    request.py_kv_transfer_start_time = 0.0
    monkeypatch.setattr(
        "tensorrt_llm._torch.disaggregation.orchestration.coordinator.time.monotonic",
        lambda: 2.0,
    )
    group.run(lambda rank: ranks[rank].coordinator.poll_gen_transfers())
    assert request.state == LlmRequestState.DISAGG_TRANS_ERROR
    assert [h.effects.failed for h in ranks] == [[], []]
    assert [h.dist.calls for h in ranks] == [[], []]

    # A model batch appears on the owning rank: the response pass skips the
    # retired request (its error response belongs to the vote below).
    executor = object.__new__(PyExecutor)
    executor.active_requests = [request]
    executor._is_kv_manager_v2 = False
    executor.perf_manager = Mock()
    executor.iter_counter = 0
    executor.stream_interval = 1
    executor.first_content_emit_iters = 1
    executor.gather_all_responses = False
    executor.enable_attention_dp = True
    executor.dist = ranks[0].dist
    # tp_gather only runs when a response is enqueued; none is here.
    ranks[0].dist.mapping = SimpleNamespace(tp_group=[0, 1])
    ranks[0].dist.tp_gather = Mock(return_value=[[], []])
    executor._response_channel = ResponseChannel()
    executor._pending_transfer_responses = []
    executor._is_preemption_pending = lambda request: False
    executor._disagg_coordinator = ranks[0].coordinator
    request.py_decoding_iter = 1
    assert executor._handle_responses() == []
    assert executor.active_requests == [request]
    assert request.state == LlmRequestState.DISAGG_TRANS_ERROR
    # One cancel only (the coordinator's retirement); the response pass did
    # not re-cancel the parked request.
    assert ranks[0].transceiver.call_log.count("cancel_request:7") == 1

    group.run(lambda rank: ranks[rank].coordinator.handle_errors_synced())
    assert ranks[0].effects.failed == [(_VOTE_MSG, [request], False)]
    assert ranks[1].effects.failed == [(_VOTE_MSG, [], False)]
