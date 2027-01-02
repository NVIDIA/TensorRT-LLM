# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Route authenticated CTX cancellation through real executor queue boundaries.

These tests keep queue dispatch and request identity real; the harness controls
transceiver acceptance and transport, not physical GPU/NIXL retirement.
"""

import datetime
import pickle
import time
from queue import Queue
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import pytest

__extra_import_path__ = ["../pyexecutor"]

from fake_dist import FakeDistGroup, FakeDistRank
from test_context_cancellation_executor import _executor, _prepare_activation, _prepare_fetch
from test_context_cancellation_executor import _request as _active_request
from test_queued_context_cancellation import _request as _raw_request

from tensorrt_llm._torch.pyexecutor.executor_request_queue import (
    CONTROL_REQUEST_ID,
    RequestAdmissionState,
)
from tensorrt_llm._torch.pyexecutor.llm_request import (
    ExecutorRequest,
    executor_request_to_llm_request,
)
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm.bindings import LlmRequestState
from tensorrt_llm.bindings.executor import FinishReason
from tensorrt_llm.disaggregated_params import DisaggregatedParams, DisaggScheduleStyle
from tensorrt_llm.executor.base_worker import BaseWorker
from tensorrt_llm.executor.context_cancellation import ContextCancellationReservations
from tensorrt_llm.executor.request import GenerationRequest
from tensorrt_llm.sampling_params import SamplingParams

pytestmark = pytest.mark.cpu_only


def _raw_with_token(token: str) -> ExecutorRequest:
    """Create real CTX input with its independently authenticated identity.

    Args:
        token: Unique context-request token assigned by the worker.

    Returns:
        Native input carrying Python disaggregation metadata.
    """
    request = _raw_request()
    request.py_conversation_params = None
    request.py_disaggregated_params = DisaggregatedParams(
        request_type="context_only",
        schedule_style=DisaggScheduleStyle.CONTEXT_FIRST,
        context_cancellation_token=token,
    )
    return request


def _serialized_rank(group: FakeDistGroup, rank: int) -> FakeDistRank:
    """Preserve native request serialization across the checked rank transport.

    Args:
        group: The group that checks identical collective ordering.
        rank: Rank using this transport.

    Returns:
        A checked transport that also exercises native envelope serialization.
    """
    dist = group.rank(rank)
    broadcast = dist.broadcast

    def transmit(value: object, root: int) -> object:
        """Broadcast independent serialized objects to each receiving rank."""
        return pickle.loads(pickle.dumps(broadcast(value, root)))

    dist.broadcast = transmit
    return dist


def _engines() -> tuple[FakeDistGroup, list[PyExecutor]]:
    """Build two executor ranks with real queue and checked transport order.

    Returns:
        The checked collective group and its two executor instances.
    """
    group = FakeDistGroup(2, 2)
    engines = [_executor(_serialized_rank(group, rank)) for rank in range(2)]
    for engine in engines:
        _prepare_fetch(engine)
    return group, engines


@pytest.mark.parametrize("already_waiting", [False, True])
def test_token_cancellation_completes_only_matching_queued_ctx(already_waiting: bool) -> None:
    """A token survives rank transport and cancels before admission, not its healthy peer."""
    group, engines = _engines()
    queue = engines[0].executor_request_queue
    cancelled_id = queue.enqueue_request(_raw_with_token("cancelled"))
    healthy_id = queue.enqueue_request(_raw_with_token("healthy"))

    def fetch(rank: int) -> None:
        """Fetch a replicated envelope without waiting for model work.

        Args:
            rank: Executor rank participating in the queue broadcast.
        """
        engine = engines[rank]
        engine._fetch_and_enqueue_requests(engine.waiting_queue, 1)

    if already_waiting:
        group.run(fetch)
    engines[0].cancel_context_request("cancelled")
    assert queue.pending_cancellation_ids() == set()
    group.run(fetch)

    for engine in engines:
        assert engine.canceled_req_ids == [cancelled_id]
        engine._cancel_queued_requests(engine.waiting_queue)
        assert [item.id for item in engine.waiting_queue] == [healthy_id]
        assert not engine.canceled_req_ids
        engine._do_terminate_request.assert_not_called()
        engine.async_transfer_manager.kv_cache_manager.unpin_blocks_by_id.assert_not_called()
    engines[0]._enqueue_responses.assert_called_once()
    engines[1]._enqueue_responses.assert_called_once()
    responses = engines[0]._enqueue_responses.call_args.args[0]
    assert len(responses) == 1 and responses[0][0] == cancelled_id
    assert responses[0][1].result.get_result().finish_reasons == [FinishReason.CANCELLED]
    assert engines[1]._enqueue_responses.call_args.args[0] == []


@pytest.mark.parametrize("retained_only", [False, True])
def test_token_abort_preserves_retained_owner_and_earlier_result(retained_only: bool) -> None:
    """Token routing reaches retained CTX without reinterpreting IDs or releasing resources."""
    engine = _executor()
    request, healthy = _active_request(11), _active_request(101)
    request.py_disaggregated_params.context_cancellation_token = "target"
    healthy.py_disaggregated_params.context_cancellation_token = "healthy"
    engine.async_transfer_manager.start_transfer(request)
    engine.active_requests = [healthy] if retained_only else [request, healthy]
    if retained_only:
        request.state = LlmRequestState.GENERATION_COMPLETE
    previous_state = request.state

    engine.cancel_context_request("target")
    engine.cancel_context_request("target")
    engine.disagg.request_logical_context_cancellation.assert_not_called()
    queued = engine.executor_request_queue.get_from_request_queue(
        datetime.timedelta(0), wait_for_batch=False
    )
    assert len(queued) == 2
    engine._handle_special_queue_items(queued)
    assert engine._progress_context_cancellations([healthy]) == [healthy]

    engine.disagg.request_logical_context_cancellation.assert_called_once_with(request)
    assert engine.active_requests == [healthy]
    assert engine.async_transfer_manager.requests_in_transfer() == {11: request}
    engine.async_transfer_manager.kv_cache_manager.unpin_blocks_by_id.assert_not_called()
    engine._do_terminate_request.assert_not_called()
    assert not engine.canceled_req_ids
    if retained_only:
        assert request.state == previous_state
        engine._enqueue_responses.assert_not_called()


def test_batched_token_cancellations_scan_existing_work_once_in_queue_order() -> None:
    """A burst sees only preceding submits, without rescanning existing work per token."""
    engine = _executor()
    queue = engine.executor_request_queue
    transfers = engine.async_transfer_manager
    active = _active_request(101)
    active.py_disaggregated_params.context_cancellation_token = "active"
    engine.active_requests.append(active)
    transfers.start_transfer(active)

    with patch.object(
        transfers, "requests_in_transfer", wraps=transfers.requests_in_transfer
    ) as scan:
        waiting_id = queue.enqueue_request(_raw_with_token("waiting"))
        items = queue.get_from_request_queue(datetime.timedelta(0), wait_for_batch=False)
        engine.waiting_queue.add_requests(engine._handle_special_queue_items(items))
        scan.assert_not_called()

        engine.cancel_context_request("later")
        later_id = queue.enqueue_request(_raw_with_token("later"))
        engine.cancel_context_request("active")
        engine.cancel_context_request("active")
        engine.cancel_context_request("later")
        engine.cancel_context_request("waiting")
        items = queue.get_from_request_queue(datetime.timedelta(0), wait_for_batch=False)
        accepted = engine._handle_special_queue_items(items)

        assert [item.id for item in accepted] == [later_id]
        assert engine.canceled_req_ids == [101, 101, later_id, waiting_id]
        scan.assert_called_once_with()


def _worker(engine: PyExecutor) -> BaseWorker:
    """Keep worker admission and queue insertion real without starting model threads."""
    worker = object.__new__(BaseWorker)
    worker.doing_shutdown = True
    worker.start = Mock()
    worker._error_queue = Queue()
    worker.rank = 0
    worker.engine = engine
    worker._lora_manager = None
    worker.max_seq_len = 32
    worker.proxy_holds_results = False
    worker._results = {}
    worker._client_id_to_request_id = {}
    worker._context_cancellation_reservations = ContextCancellationReservations()
    return worker


def _reserve(worker: BaseWorker, rid: int, client: int) -> tuple[GenerationRequest, str]:
    """Reserve a fresh instance even when a later client reuses a pairing ID."""
    expires_at_ms = time.time_ns() // 1_000_000 + 60_000
    token = worker.reserve_context_cancellation(rid, f"{client:032x}", expires_at_ms)
    request = GenerationRequest(
        prompt_token_ids=[10, 11],
        sampling_params=SamplingParams(max_tokens=1, end_id=2),
        disaggregated_params=DisaggregatedParams(
            request_type="context_only",
            disagg_request_id=rid,
            schedule_style=DisaggScheduleStyle.CONTEXT_FIRST,
            context_cancellation_token=token,
        ),
    )
    request.set_id(client)
    return request, token


@pytest.mark.parametrize("after_activation", [False, True], ids=["queued", "active"])
def test_worker_cancel_across_activation(after_activation: bool) -> None:
    """Use the same worker token on either side of real executor admission."""
    group, engines = _engines()
    worker = _worker(engines[0])
    target, token = _reserve(worker, 11, 101)
    healthy, _ = _reserve(worker, 22, 202)
    for engine in engines:
        engine.dist.cp_config = {}
        engine.dist.cp_rank = 0
        _prepare_activation(engine, max_active=2)
        engine._validate_request = Mock()  # No model or cache budget in this fixture.

    def activate(rank: int) -> None:
        engine = engines[rank]
        new = engine._fetch_and_activate_new_requests()
        engine._progress_context_cancellations(new)

    worker.submit(target)
    if after_activation:
        group.run(activate)
        for engine in engines:
            (active,) = engine.active_requests
            assert active.py_disaggregated_params.context_cancellation_token == token
    worker.submit(healthy)
    for _ in range(2):
        assert worker.cancel_context_cancellation(token) == "queued"
    group.run(activate)
    for engine in engines:
        assert [req.py_request_id for req in engine.active_requests] == [22]
        assert not engine.canceled_req_ids and not engine.waiting_queue
        assert engine._do_terminate_request.call_count == int(after_activation)
        engine._enqueue_responses.assert_called_once()
    ((rid, response),) = engines[0]._enqueue_responses.call_args.args[0]
    assert rid == 11 and response.client_id == 101
    assert response.result.get_result().finish_reasons == [FinishReason.CANCELLED]


def test_token_cancel_drain_preserves_future_submit_and_cancel_order() -> None:
    """Drain only retained work. A stale cancel must not affect a reused pairing ID."""
    group, engines = _engines()
    worker = _worker(engines[0])
    queue = engines[0].executor_request_queue
    old, old_token = _reserve(worker, 11, 101)
    future, future_token = _reserve(worker, 22, 202)
    worker.submit(old)
    queue.enqueue_control_request(control_id="drain")
    worker.submit(future)
    queue.begin_sleep_transition(["weights"])
    assert not engines[0].can_enqueue_requests()
    assert worker.cancel_context_cancellation(future_token) == "queued"

    def fetch(rank: int) -> None:
        """Run the actual control-aware request fetch on one rank.

        Args:
            rank: Participating executor rank.
        """
        engine = engines[rank]
        engine._fetch_and_enqueue_requests(engine.waiting_queue, 0)

    group.run(fetch)
    retained = []
    for engine in engines:
        item = engine.waiting_queue.pop_request()
        assert item.id == 11 and item.request is not None
        request = executor_request_to_llm_request(item.id, item.request, [], False)
        engine.async_transfer_manager.start_transfer(request)
        request.finish_by_reason(FinishReason.LENGTH)
        retained.append(request)
    assert worker._pop_result(101) is not None
    assert worker.cancel_context_cancellation(old_token) == "queued"
    group.run(fetch)
    for engine, request in zip(engines, retained):
        assert engine.control_requests[0].id == CONTROL_REQUEST_ID
        assert not engine.waiting_queue
        assert engine.canceled_req_ids == [request.py_request_id]
        assert engine._progress_context_cancellations([]) == []
        assert engine.disagg.request_logical_context_cancellation.call_args_list == [call(request)]
        engine.async_transfer_manager.kv_cache_manager.unpin_blocks_by_id.assert_not_called()
        assert request.is_finished_due_to_length and not request.is_finished_due_to_cancellation
        engine._enqueue_responses.assert_not_called()
    deferred = engines[0].request_accumulated
    assert len(deferred) == 2
    assert deferred[0].id == 22 and deferred[0].context_cancellation_token == future_token
    assert deferred[1].cancel_context_token == future_token
    assert engines[1].request_accumulated == []
    group.run(lambda rank: engines[rank]._handle_control_request())
    for engine, request in zip(engines, retained):
        assert engine.control_requests[0].control_id == "drain"
        assert engine.async_transfer_manager.end_transfer(request)
        engine.disable_overlap_scheduler = True
        engine.control_request_barrier = Mock()
        engine.control_action_done = Mock()
        engine.dwdp_manager = None
    with patch("torch.cuda.synchronize"):
        group.run(lambda rank: engines[rank]._handle_control_request())
    queue.abort_sleep_transition()
    successor, successor_token = _reserve(worker, 11, 303)
    worker.submit(successor)
    assert worker.cancel_context_cancellation(old_token) == "queued"
    assert queue.get_request_queue_size() == 2  # Successor and stale cancellation.
    group.run(fetch)
    for engine in engines:
        assert not engine.control_requests and not engine.request_accumulated
        assert engine.canceled_req_ids == [22]
        engine._cancel_queued_requests(engine.waiting_queue)
        (remaining,) = engine.waiting_queue
        assert remaining.id == 11 and remaining.context_cancellation_token == successor_token
        assert not engine.canceled_req_ids
        engine._enqueue_responses.assert_called_once()
    ((rid, response),) = engines[0]._enqueue_responses.call_args.args[0]
    assert rid == 22 and response.client_id == 202
    assert response.result.get_result().finish_reasons == [FinishReason.CANCELLED]
    assert engines[1]._enqueue_responses.call_args.args[0] == []
    assert [name for name, _ in engines[0].dist.calls] == [
        name for name, _ in engines[1].dist.calls
    ]


def _pipelined(engines: list[PyExecutor]) -> None:
    """Arm the pipelined request-count probe over the checked transport (one probe per fetch)."""
    for engine in engines:
        dist = engine.dist
        dist.supports_nonblocking_int64_broadcast = True
        dist.supports_single_round_broadcast = False

        def ibroadcast_int64(values: list[int], root: int = 0, dist=dist) -> SimpleNamespace:
            count = dist.broadcast_int64(list(values), root)
            return SimpleNamespace(wait=lambda: count)

        dist.ibroadcast_int64 = ibroadcast_int64
        assert engine.request_broadcaster.pipeline_count_probe()


@pytest.mark.parametrize("behind", ["submit", "control"])
def test_pipelined_probe_holds_work_fetched_behind_a_drain_control(behind: str) -> None:
    """Work fetched after a drain control but announced before that control was delivered waits for it."""
    group, engines = _engines()
    _pipelined(engines)
    queue = engines[0].executor_request_queue

    def fetch(rank: int) -> None:
        engine = engines[rank]
        # A live request keeps the passes busy: an idle pass delivers what it fetches at once.
        engine._fetch_and_enqueue_requests(engine.waiting_queue, 1)

    queue.enqueue_control_request(control_id="drain")
    group.run(fetch)  # announces the control
    later = queue.enqueue_request(_raw_with_token("later")) if behind == "submit" else None
    if behind == "control":
        queue.enqueue_control_request(control_id="next")
    group.run(fetch)  # delivers the control and announces the later item
    group.run(fetch)  # a drain pass
    for engine in engines:
        assert [item.control_id for item in engine.control_requests] == ["drain"]
        assert not engine.waiting_queue
    held = engines[0].request_accumulated
    assert len(held) == 1 and engines[1].request_accumulated == []
    assert held[0].id == later if behind == "submit" else held[0].control_id == "next"

    for engine in engines:
        engine.control_requests.clear()  # the control completes
    group.run(fetch)
    group.run(fetch)
    for engine in engines:
        if behind == "submit":
            assert [item.id for item in engine.waiting_queue] == [later]
        else:
            assert [item.control_id for item in engine.control_requests] == ["next"]
    assert [name for name, _ in engines[0].dist.calls] == [
        name for name, _ in engines[1].dist.calls
    ]


@pytest.mark.parametrize("retained_only", [False, True])
def test_token_cancel_drain_finds_work_on_another_attention_dp_rank(
    retained_only: bool,
) -> None:
    """The fixed drain collective includes remote tokens without admitting future work."""
    group, engines = _engines()
    for engine in engines:
        engine.enable_attention_dp = True
    request = _active_request(11)
    request.py_disaggregated_params.context_cancellation_token = "remote"
    if retained_only:
        engines[1].async_transfer_manager.start_transfer(request)
    else:
        engines[1].active_requests.append(request)
    queue = engines[0].executor_request_queue
    future_id = queue.enqueue_request(_raw_with_token("future"))
    engines[0].cancel_context_request("future")
    engines[0].cancel_context_request("remote")
    fetched = [None, None]

    def fetch(rank: int) -> None:
        """Run the real symmetric drain fetch with rank-local request ownership."""
        engine = engines[rank]
        fetched[rank] = engine._fetch_drain_cancellations(engine.waiting_queue)

    group.run(fetch)
    assert [item.cancel_context_token for item in fetched[0]] == ["remote"]
    assert fetched[1] == []
    for engine in engines:
        engine._handle_special_queue_items(fetched[0])
    assert engines[0].canceled_req_ids == []
    assert engines[1].canceled_req_ids == [11]
    deferred = engines[0].request_accumulated
    assert len(deferred) == 2
    assert deferred[0].id == future_id
    assert deferred[1].cancel_context_token == "future"
    assert not engines[1].request_accumulated
    for engine in engines:
        engine._do_terminate_request.assert_not_called()
        engine.async_transfer_manager.kv_cache_manager.unpin_blocks_by_id.assert_not_called()
    assert [name for name, _ in engines[0].dist.calls] == [
        name for name, _ in engines[1].dist.calls
    ]


def test_nonmatching_token_does_not_cancel_or_create_pending_state() -> None:
    """A retired token cannot attach cancellation to another request instance."""
    engine = _executor()
    request = _active_request()
    request.py_disaggregated_params.context_cancellation_token = "successor"
    engine.active_requests.append(request)
    engine.cancel_context_request("old")
    queued = engine.executor_request_queue.get_from_request_queue(
        datetime.timedelta(0), wait_for_batch=False
    )
    assert len(queued) == 1
    assert engine._handle_special_queue_items(queued) == []
    assert not engine.canceled_req_ids
    assert engine._progress_context_cancellations([request]) == [request]
    engine.disagg.request_logical_context_cancellation.assert_not_called()


@pytest.mark.parametrize(
    "state,accepted",
    [
        (RequestAdmissionState.RUNNING, True),
        (RequestAdmissionState.PARKING, True),
        (RequestAdmissionState.PARKED, False),
        (RequestAdmissionState.FAILED, False),
    ],
)
def test_token_cancel_receipt_means_queue_only(
    state: RequestAdmissionState, accepted: bool
) -> None:
    """Queue acceptance does not claim that executor handling or retirement finished."""
    engine = _executor()
    engine.executor_request_queue.admission_state = state
    if accepted:
        engine.cancel_context_request("target")
    else:
        with pytest.raises(RuntimeError, match="cancellation queue is closed"):
            engine.cancel_context_request("target")
    assert engine.executor_request_queue.request_queue.qsize() == int(accepted)
    assert not engine.canceled_req_ids
    engine.disagg.request_logical_context_cancellation.assert_not_called()


def test_queue_distinguishes_numeric_cancel_token_cancel_and_benchmark_vote() -> None:
    """A benchmark vote is not a cancellation, and only numeric cancels expose pending IDs."""
    engine = _executor()
    queue = engine.executor_request_queue
    engine.cancel_request(11)
    engine.cancel_context_request("11")
    queue.enqueue_benchmark_stage_vote_request()
    assert queue.pending_cancellation_ids() == {11}
    numeric, token, vote = queue.get_from_request_queue(datetime.timedelta(0), wait_for_batch=False)
    assert numeric.is_canceled_request and numeric.id == 11
    assert token.is_canceled_request and token.cancel_context_token == "11"
    assert not token.is_benchmark_stage_vote_request
    assert vote.is_benchmark_stage_vote_request and not vote.is_canceled_request


@pytest.mark.parametrize(
    ("runtime_support", "connector", "expected"),
    [(True, None, True), (False, None, False), (1, None, False), (True, object(), False)],
    ids=["supported", "unsupported", "truthy_not_true", "connector"],
)
def test_executor_context_capability_uses_coordinator(
    runtime_support: object, connector: object, expected: bool
) -> None:
    """The facade uses the coordinator, not a concrete transceiver attribute."""
    engine = _executor()
    engine.kv_cache_transceiver = None
    engine.kv_connector_manager = connector
    engine.disagg.supports_logical_context_cancellation.return_value = runtime_support
    assert engine.supports_logical_context_cancellation() is expected
    if connector is None:
        engine.disagg.supports_logical_context_cancellation.assert_called_once_with(None)
    else:
        engine.disagg.supports_logical_context_cancellation.assert_not_called()
