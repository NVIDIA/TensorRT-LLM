# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Context cancellation leaves native transfer retirement independently owned."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

__extra_import_path__ = ["../_torch/disaggregation"]

from fake_dist import FakeDistGroup, FakeDistRank
from profiler_test_utils import (
    decode_profiler_metadata,
    mock_kv_transport,
    mock_profiler,
    select_kv,
)
from test_context_cancellation_executor import _request as _native_request
from test_context_first_ownership import _KV_RESULT_REPORT_TOKEN, _native_pair, _request, _worker
from test_request_lifecycle import _executor
from test_transfer_ownership_regressions import _sole_piece

from tensorrt_llm._torch.disaggregation.base.transfer import SessionStatus, WaitResult
from tensorrt_llm._torch.disaggregation.native import transfer as transfer_mod
from tensorrt_llm._torch.disaggregation.native.extent import CacheExtent, Cancelled, Failed
from tensorrt_llm._torch.disaggregation.native.handle import TaskHandle
from tensorrt_llm._torch.disaggregation.orchestration import coordinator as coordinator_mod
from tensorrt_llm._torch.disaggregation.orchestration.coordinator import DisaggTransferCoordinator
from tensorrt_llm._torch.disaggregation.orchestration.transfer_manager import AsyncTransferManager
from tensorrt_llm._torch.disaggregation.profiler import KvTransferProfiler
from tensorrt_llm._torch.disaggregation.transceiver import KvCacheTransceiverV2
from tensorrt_llm._torch.pyexecutor.disagg_adapter import PyExecutorEffects
from tensorrt_llm._torch.pyexecutor.executor_request_queue import (
    ExecutorRequestQueue,
    RequestQueueItem,
)
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm._torch.pyexecutor.request_utils import RequestBroadcaster
from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManagerType
from tensorrt_llm._torch.pyexecutor.scheduler import FCFSWaitingQueue
from tensorrt_llm.bindings import LlmRequestState
from tensorrt_llm.disaggregated_params import DisaggScheduleStyle

pytestmark = pytest.mark.cpu_only


def _context_request() -> SimpleNamespace:
    """Build the request fields consumed by native context send retirement."""
    request = _request()
    request.is_context_only_request = True
    request.is_generation_only_request = False
    request.is_child = False
    request.py_kv_send_session_retired = False
    request.py_kv_transfer_timed_out = False
    request.state = LlmRequestState.DISAGG_CONTEXT_TRANS_IN_PROGRESS
    return request


def _harness(
    worker: transfer_mod.TransferWorker,
    request: SimpleNamespace | LlmRequest,
    session: transfer_mod.TxSession | None,
    *,
    dist: FakeDistRank | None = None,
    enable_transfer_metrics: bool = False,
) -> SimpleNamespace:
    """Run real coordinator/transfer-manager/reaper code with controlled engine effects."""
    transceiver = object.__new__(KvCacheTransceiverV2)
    transceiver._init_receive_cancellation_state()
    transceiver._enable_pipelined_transfer = False
    transceiver._context_first_ownership = True
    transceiver._pending_rank_info_admissions = None
    transceiver._send_sessions = {} if session is None else {401: session}
    transceiver._send_reqs = {} if session is None else {401: request}
    transceiver._ever_had_send_session = session is not None
    transceiver._wait_reqs = {}
    transceiver._recv_sessions = {}
    transceiver._recv_reqs = {}
    transceiver.kv_transfer_timeout_ms = 1000
    transceiver._ctx_need_tp_sync = dist is not None and dist.tp_size > 1
    transceiver._ctx_need_pp_sync = False
    transceiver._dist = dist if dist is not None else Mock(tp_size=1)
    transceiver._transfer_worker = worker
    # Expiring unrelated peer-discovery metadata is outside this cancellation test.
    worker.sweep_stale_req_infos = Mock()
    manager = Mock(spec=["store_blocks_for_reuse", "unpin_blocks_by_id"])
    manager.store_blocks_for_reuse.return_value = 91
    transfers = AsyncTransferManager(
        SimpleNamespace(resource_managers={ResourceManagerType.KV_CACHE_MANAGER: manager})
    )
    active = []
    registry = SimpleNamespace(
        contains=lambda req: req in active,
        active_requests=lambda: active,
        remove=active.remove,
        canceled_request_ids=lambda: [],
    )
    effects = Mock()
    coordinator = DisaggTransferCoordinator(
        transceiver=transceiver,
        transfer_manager=transfers,
        kv_cache_manager=manager,
        dist=dist if dist is not None else SimpleNamespace(world_size=1),
        effects=effects,
        registry=registry,
        enable_attention_dp=False,
        enable_transfer_metrics=enable_transfer_metrics,
    )
    return SimpleNamespace(
        transceiver=transceiver,
        coordinator=coordinator,
        transfers=transfers,
        manager=manager,
        active=active,
        effects=effects,
    )


@pytest.mark.parametrize(
    "enabled,context_only,style,rid,expected",
    [
        (True, True, DisaggScheduleStyle.CONTEXT_FIRST, 401, True),
        (False, True, DisaggScheduleStyle.CONTEXT_FIRST, 401, False),
        (True, False, DisaggScheduleStyle.CONTEXT_FIRST, 401, False),
        (True, True, DisaggScheduleStyle.GENERATION_FIRST, 401, False),
        (True, True, DisaggScheduleStyle.CONTEXT_FIRST, -1, False),
        (True, True, DisaggScheduleStyle.CONTEXT_FIRST, True, False),
    ],
)
def test_logical_context_cancel_keeps_the_qualified_profile_gate(
    enabled: bool,
    context_only: bool,
    style: DisaggScheduleStyle,
    rid: int,
    expected: bool,
) -> None:
    """Cancellation does not silently activate another layout, direction, or identity."""
    request = _context_request()
    request.is_context_only_request = context_only
    request.py_disaggregated_params.schedule_style = style
    request.py_disaggregated_params.disagg_request_id = rid
    harness = _harness(_worker(), request, None)
    harness.transceiver._context_first_ownership = enabled

    assert harness.coordinator.supports_logical_context_cancellation() is enabled
    assert harness.coordinator.supports_logical_context_cancellation(request) is expected
    assert harness.coordinator.request_logical_context_cancellation(request) is expected
    assert request.py_kv_send_session_retired is expected
    assert not harness.transfers.requests_in_transfer()
    harness.effects.terminate_request.assert_not_called()


def test_context_cancel_before_publication_prevents_a_new_send() -> None:
    """Cancellation without a send session creates no peer or transfer dependency."""
    request = _context_request()
    request.state = LlmRequestState.DISAGG_CONTEXT_WAIT_SCHEDULER
    harness = _harness(_worker(), request, None)
    harness.transceiver._transfer_worker.create_tx_session = Mock()
    harness.transceiver._wait_reqs[request.py_disaggregated_params.disagg_request_id] = request

    assert harness.coordinator.request_logical_context_cancellation(request)
    assert harness.coordinator.request_logical_context_cancellation(request)
    assert not harness.transceiver._wait_reqs
    assert harness.transceiver.has_retired_send_session(request)
    assert harness.transceiver._get_or_create_send_session(request) is None
    harness.transceiver._transfer_worker.create_tx_session.assert_not_called()


@pytest.mark.parametrize("result_already_sent", [False, True])
def test_context_cancel_preserves_an_earlier_request_failure(
    result_already_sent: bool,
) -> None:
    """Stopping a send preserves a committed request error without replaying its result."""
    worker = _worker()
    request = _context_request()
    tx = worker.create_tx_session(request)
    tx.send(_sole_piece(tokens=16))
    harness = _harness(worker, request, tx)
    harness.transfers.start_transfer(request)
    request.state = LlmRequestState.DISAGG_TRANS_ERROR
    tx.set_exception("original failure")
    if not result_already_sent:
        harness.active.append(request)

        def fail_requests(*_args: object, **_kwargs: object) -> None:
            harness.active.remove(request)

        harness.effects.fail_requests.side_effect = fail_requests

    assert harness.coordinator.request_logical_context_cancellation(request)
    assert request.state is LlmRequestState.DISAGG_TRANS_ERROR
    harness.coordinator.reap_context_sends()
    harness.coordinator.reap_context_sends()

    assert request.state is LlmRequestState.DISAGG_TRANS_ERROR
    harness.manager.unpin_blocks_by_id.assert_called_once_with(91)
    harness.effects.stage_transfer_response.assert_not_called()
    if result_already_sent:
        harness.effects.fail_requests.assert_not_called()
        harness.effects.terminate_request.assert_called_once_with(request)
    else:
        harness.effects.fail_requests.assert_called_once()
        harness.effects.terminate_request.assert_not_called()
    assert not harness.coordinator._context_cancellation_drains


def test_native_failure_cannot_independently_rewrite_request_cancellation() -> None:
    """A rank-local task error is not a synchronized request outcome."""
    worker = _worker()
    request = _context_request()
    tx = worker.create_tx_session(request)
    tx.send(_sole_piece(tokens=16))
    harness = _harness(worker, request, tx, enable_transfer_metrics=True)
    harness.transfers.start_transfer(request)
    handle = TaskHandle(tx, tx.kv_tasks[0], token_end=16)
    tx.set_exception("rank-local transfer failure")

    assert harness.coordinator.request_logical_context_cancellation(request)
    assert request.state is LlmRequestState.DISAGG_CONTEXT_TRANS_IN_PROGRESS
    assert isinstance(handle.poll(), Failed)
    # The executor commits the synchronized request cancellation independently
    # of this native task's earlier outcome.
    request.state = LlmRequestState.GENERATION_COMPLETE
    harness.coordinator.reap_context_sends()
    harness.coordinator.reap_context_sends()

    assert request.state is LlmRequestState.GENERATION_COMPLETE
    assert harness.coordinator.transfer_outcomes == (0, 1, 0)
    assert isinstance(handle.poll(), Failed)
    harness.manager.unpin_blocks_by_id.assert_called_once_with(91)
    harness.effects.terminate_request.assert_called_once_with(request)
    harness.effects.fail_requests.assert_not_called()
    harness.effects.stage_transfer_response.assert_not_called()


def test_context_retirement_leaves_a_pending_logical_response_to_the_executor() -> None:
    """A fast physical drain cannot publish or terminate ahead of the cancel response."""
    worker = _worker()
    request = _context_request()
    tx = worker.create_tx_session(request)
    tx.send(_sole_piece(tokens=16))
    harness = _harness(worker, request, tx)
    harness.transfers.start_transfer(request)
    harness.active.append(request)

    assert harness.coordinator.request_logical_context_cancellation(request)
    request.state = LlmRequestState.GENERATION_COMPLETE
    harness.coordinator.reap_context_sends()

    assert request.state is LlmRequestState.GENERATION_COMPLETE
    assert harness.active == [request]
    harness.manager.unpin_blocks_by_id.assert_called_once_with(91)
    harness.effects.terminate_request.assert_not_called()
    harness.effects.stage_transfer_response.assert_not_called()


@pytest.mark.parametrize("result_already_sent", [False, True])
def test_context_cancel_without_gen_retires_once_and_fences_late_receiver(
    result_already_sent: bool,
) -> None:
    """A source with no receiver can retire without fabricating a GEN request."""
    worker = _worker()
    request = _context_request()
    tx = worker.create_tx_session(request)
    tx.send(_sole_piece(tokens=16))
    harness = _harness(worker, request, tx)
    harness.transfers.start_transfer(request)
    if not result_already_sent:
        request.state = LlmRequestState.GENERATION_COMPLETE
    original_state = request.state
    assert not worker._sender._peer_requests

    assert harness.coordinator.request_logical_context_cancellation(request)
    assert harness.coordinator.request_logical_context_cancellation(request)
    # A legacy cancellation caller cannot bypass the normal retirement reaper.
    drain_started = tx._retirement._drain_started
    worker._retirement_watchdog.clock = lambda: 2.0
    assert not harness.transceiver.cancel_request(request)
    assert tx._retirement._drain_started == drain_started
    assert harness.transceiver._send_sessions[401] is tx
    assert harness.transfers.requests_in_transfer()[401] is request
    harness.manager.unpin_blocks_by_id.assert_not_called()

    harness.coordinator.reap_context_sends()
    harness.coordinator.reap_context_sends()

    assert not harness.transceiver._send_sessions
    assert not harness.transfers.requests_in_transfer()
    harness.manager.unpin_blocks_by_id.assert_called_once_with(91)
    harness.effects.terminate_request.assert_called_once_with(request)
    harness.effects.stage_transfer_response.assert_not_called()
    harness.effects.fail_requests.assert_not_called()
    if not result_already_sent:
        assert request.state is original_state
    assert not harness.coordinator._context_cancellation_drains
    assert not worker._retirement_watchdog._owners

    late = transfer_mod.RecvReqInfo(
        sender_req_id=401,
        instance_name="gen",
        instance_rank=0,
        block_ids_per_layer_groups=[],
        unique_rid=401,
        slice_id=0,
        context_first=True,
    )
    worker._sender._queue_session_quiescence = Mock()
    worker._sender._save_peer_req_info = Mock()
    worker._sender._respond_with_kv(
        b"peer", [b"REQUEST_DATA", late.to_bytes(), _KV_RESULT_REPORT_TOKEN]
    )
    worker._sender._queue_session_quiescence.assert_called_once_with(401, "gen", 0)
    worker._sender._save_peer_req_info.assert_not_called()
    assert not worker._sender._sessions


def _assert_transfer_only_progress(
    harness: SimpleNamespace,
    dist: FakeDistRank,
    monkeypatch: pytest.MonkeyPatch,
    executor: PyExecutor | None = None,
) -> PyExecutor:
    """Check that idle and shutdown paths keep the transfer progressing.

    Args:
        harness: Native transfer state for this rank.
        dist: Rank that owns the request.
        monkeypatch: Check that the idle queue read does not block.
        executor: Existing executor to keep its response channel, or None for a new one.

    Returns:
        The executor with the transfer still active.
    """
    if executor is None:
        executor = object.__new__(PyExecutor)
    executor.dist = dist
    executor._disagg_coordinator = harness.coordinator
    executor.kv_cache_transceiver = harness.transceiver
    executor.async_transfer_manager = harness.transfers
    executor.kv_connector_manager = None
    executor.active_requests = harness.active
    executor.canceled_req_ids = []
    executor.waiting_queue = FCFSWaitingQueue()
    executor.is_shutdown = True
    assert executor._has_pending_context_retirement()
    assert not executor.should_stop_processing

    executor.is_shutdown = False
    executor.enable_attention_dp = False
    executor.control_requests = []
    executor.request_accumulated = []
    executor._disable_mpi = False
    executor.hang_detector = SimpleNamespace(pause=nullcontext)
    executor.executor_request_queue = ExecutorRequestQueue(
        dist=dist, max_batch_size=8, enable_iter_perf_stats=False, batch_wait_timeout_ms=1000
    )
    request_queue = executor.executor_request_queue.request_queue
    original_get = request_queue.get

    def nonblocking_get(block: bool = True, timeout: float | None = None) -> RequestQueueItem:
        assert not block, "Rank-aligned retirement must not wait to fill a request batch"
        return original_get(block=block, timeout=timeout)

    monkeypatch.setattr(request_queue, "get", nonblocking_get)
    executor.request_broadcaster = Mock()
    executor.request_broadcaster.broadcast.return_value = []
    executor._fetch_and_enqueue_requests(executor.waiting_queue, len(harness.active))
    executor.request_broadcaster.broadcast.assert_called_once_with([], prefer_cpu=False)
    return executor


def test_tp_token_cancel_after_ctx_reply_without_gen(monkeypatch: pytest.MonkeyPatch) -> None:
    """Both ranks must retire the send after the CTX reply without further traffic."""
    group = FakeDistGroup(world_size=2, tp_size=2)
    ranks = []
    for rank in range(2):
        request = _native_request(401)
        request.py_disaggregated_params.context_cancellation_token = "target"
        request.state = LlmRequestState.GENERATION_IN_PROGRESS
        request.add_new_tokens([42])
        harness = _harness(_worker(), request, None, dist=group.rank(rank))
        harness.transceiver._context_first_ownership_logged = True
        harness.transceiver._dp_rank = 0
        harness.transceiver._context_info_endpoint = "ctx-info"
        extent = CacheExtent(name=401, local=_sole_piece(tokens=request.prompt_len))
        harness.transceiver._create_cache_extent = Mock(return_value=extent)
        harness.active.append(request)
        harness.coordinator.send_completed_context([request])
        executor, mocks = _executor()
        _assert_transfer_only_progress(harness, group.rank(rank), monkeypatch, executor)
        executor.request_broadcaster = RequestBroadcaster(executor.dist, executor.hang_detector)
        harness.coordinator._effects = PyExecutorEffects(executor)
        executor.perf_manager = Mock(enabled=False)
        executor.force_terminate_ctx_for_partial_reuse = False
        mocks.kv_cache_manager.has_pending_preemption.return_value = False
        if rank == 0:
            mocks.enqueue_responses.side_effect = executor._response_channel.publish
        executor._handle_responses()
        assert not executor.active_requests
        assert not harness.transceiver._transfer_worker._sender._peer_requests
        ranks.append((executor, request, harness, mocks))

    root = ranks[0][0]
    (reply,) = root._await_any_response(timeout=0)
    assert not reply.has_error() and reply.result.is_final

    def fetch(rank: int) -> None:
        engine = ranks[rank][0]
        engine._fetch_and_enqueue_requests(engine.waiting_queue, 0)
        assert engine._progress_context_cancellations([]) == []

    for _ in range(2):
        root.cancel_context_request("target")
    group.run(fetch)
    for executor, request, harness, mocks in ranks:
        assert not executor.canceled_req_ids
        assert harness.transceiver._send_sessions[401].status == SessionStatus.CANCELLED
        assert harness.transfers.requests_in_transfer()[401] is request
        harness.manager.unpin_blocks_by_id.assert_not_called()
        mocks.resource_manager.free_resources.assert_not_called()

    group.run(fetch)
    for _ in range(2):
        group.run(lambda rank: ranks[rank][0].disagg.poll_progress_when_idle(batch_is_empty=True))
        for executor, request, harness, mocks in ranks:
            assert request.py_kv_send_session_retired and request.py_request_terminated
            assert not request.is_finished_due_to_cancellation
            assert not harness.transceiver._send_sessions and not harness.transceiver._send_reqs
            assert not harness.transfers.requests_in_transfer()
            harness.manager.unpin_blocks_by_id.assert_called_once_with(91)
            mocks.resource_manager.free_resources.assert_called_once_with(request)
            mocks.enqueue_responses.assert_called_once()
            assert not executor._pending_transfer_responses
    assert not root._await_any_response(timeout=0)
    assert reply.result.get_result().context_phase_params.first_gen_tokens == [42]


def _profile_context_sends(
    monkeypatch: pytest.MonkeyPatch, ranks: list[SimpleNamespace], requests: list[SimpleNamespace]
) -> list[list[str]]:
    """Observe the already-submitted sends across the fake ranks' polling threads."""
    events: list[list[str]] = [[] for _ in ranks]

    def record(name: str, args: str) -> None:
        if name.startswith("trtllm::kv_transfer_"):
            _, fields = decode_profiler_metadata(args)
            rank = fields["kv.rank"]
            assert isinstance(rank, int)
            events[rank].append(name)

    select_kv(monkeypatch)
    mock_profiler(monkeypatch, record)
    for rank, (harness, request) in enumerate(zip(ranks, requests)):
        request.request_id = request.py_request_id
        owner = harness.transceiver
        mock_kv_transport(monkeypatch, owner, "respond_and_send_async", lambda req: None)
        owner._kv_profiler = KvTransferProfiler(owner, "NIXL", rank)
        owner.respond_and_send_async(request)
    return events


@pytest.mark.parametrize("connector_pending", [False, True], ids=["send-only", "connector-save"])
def test_send_poll_counts_one_rank_observed_deadline_on_every_rank(
    monkeypatch: pytest.MonkeyPatch, connector_pending: bool
) -> None:
    """Both writers finish, but only one rank's executor saw the 1 s deadline expire.

    Every rank counts the timeout once, and a KV connector save that still reads the
    pages keeps them pinned until the connector releases its own claim.
    """
    monkeypatch.setattr(coordinator_mod, "is_disagg_inflight_cancel_enabled", lambda: False)
    monkeypatch.setattr(coordinator_mod, "prepare_response", Mock(return_value=None))
    group = FakeDistGroup(world_size=2, tp_size=2)
    ranks = []
    requests = []
    for rank in range(2):
        request = _context_request()
        request.py_kv_transfer_start_time = 0.0
        request.py_kv_transfer_committed_cause = None
        request.is_disagg_generation_transmission_in_progress = False
        session = SimpleNamespace(
            _enforce_physical_ownership=False,
            disagg_request_id=401,
            is_completed=Mock(return_value=True),
            has_failed=Mock(return_value=False),
            wait_complete=Mock(return_value=WaitResult.COMPLETED),
            status=SessionStatus.TRANSFERRED,
            has_transferring_tasks=Mock(return_value=False),
            timed_out=False,
            close=Mock(return_value=True),
        )
        harness = _harness(
            _worker(), request, session, dist=group.rank(rank), enable_transfer_metrics=True
        )
        harness.transfers.start_transfer(request)
        if connector_pending:
            harness.transfers.start_transfer(request)  # The connector's save claim.
        harness.active.append(request)
        # The executors observe 700 ms on rank 0 and 1100 ms on rank 1.
        harness.coordinator._flag_transfer_timeout(
            request, "context", 1000, current_time=1.1 if rank == 1 else 0.7
        )
        ranks.append(harness)
        requests.append(request)
    assert [request.py_kv_transfer_timed_out for request in requests] == [False, True]
    assert [harness.coordinator.transfer_outcomes for harness in ranks] == [(0, 0, 0), (0, 0, 1)]

    events = _profile_context_sends(monkeypatch, ranks, requests)
    for _ in range(2):
        group.run(lambda rank: ranks[rank].coordinator.reap_context_sends())
        assert events == [["trtllm::kv_transfer_submit", "trtllm::kv_transfer_complete"]] * 2
        for rank, (harness, request) in enumerate(zip(ranks, requests)):
            assert harness.coordinator.transfer_outcomes == (0, 0, 1)
            assert request.py_kv_transfer_committed_cause == "timeout"
            # Only the rank whose own deadline expired keeps the executor flag.
            assert request.py_kv_transfer_timed_out is (rank == 1)
            assert not harness.transceiver._send_sessions
            harness.effects.fail_requests.assert_not_called()
            if connector_pending:
                assert harness.transfers.requests_in_transfer() == {401: request}
                harness.manager.unpin_blocks_by_id.assert_not_called()
            else:
                assert not harness.transfers.requests_in_transfer()
                harness.manager.unpin_blocks_by_id.assert_called_once_with(91)

    if connector_pending:
        # The connector reports its save; only then are the pages released.
        for harness, request in zip(ranks, requests):
            harness.coordinator.release_transfer(request)
            assert not harness.transfers.requests_in_transfer()
            harness.manager.unpin_blocks_by_id.assert_called_once_with(91)
            assert harness.coordinator.transfer_outcomes == (0, 0, 1)

    assert [name for name, _ in group.rank(0).calls] == [name for name, _ in group.rank(1).calls]


@pytest.mark.parametrize("local_abort", [False, True], ids=["protocol-cancel", "local-abort"])
@pytest.mark.parametrize("peer_failed", [True, False], ids=["peer-backend-error", "cancel-only"])
def test_cancelled_partial_send_counts_a_peer_backend_error_on_every_rank(
    monkeypatch: pytest.MonkeyPatch, peer_failed: bool, local_abort: bool
) -> None:
    """A send that one rank failed before it was cancelled counts one error on each rank.

    The cancellation comes from the generation peer, with or without a later client abort.

    The send has no transfer-manager entry yet, as for an intermediate pipelined chunk,
    so only the request keeps the agreed cause.
    """
    monkeypatch.setattr(coordinator_mod, "is_disagg_inflight_cancel_enabled", lambda: False)
    group = FakeDistGroup(world_size=2, tp_size=2)
    ranks = []
    requests = []
    for rank in range(2):
        request = _context_request()
        request.py_kv_transfer_committed_cause = None
        request.is_disagg_generation_transmission_in_progress = False
        session = SimpleNamespace(
            _enforce_physical_ownership=False,
            disagg_request_id=401,
            is_completed=Mock(return_value=False),
            has_failed=Mock(return_value=True),
            wait_complete=Mock(return_value=WaitResult.FAILED),
            status=SessionStatus.CANCELLED,
            has_transferring_tasks=Mock(return_value=False),
            timed_out=False,
            # Only rank 1's send committed a backend error before the abort.
            committed_failure=peer_failed and rank == 1,
            close=Mock(return_value=True),
        )
        harness = _harness(
            _worker(), request, session, dist=group.rank(rank), enable_transfer_metrics=True
        )
        harness.active.append(request)
        ranks.append(harness)
        requests.append(request)

    expected = (0, 1, 0) if peer_failed else (0, 0, 0)
    for _ in range(2):
        group.run(lambda rank: ranks[rank].coordinator.reap_context_sends())
        # The reaper settles the agreed cause; the generation peer's cancel needs no
        # local client abort to be counted.
        for harness in ranks:
            assert harness.coordinator.transfer_outcomes == expected
    for harness, request in zip(ranks, requests):
        assert not harness.transceiver._send_sessions
        assert not harness.transfers.requests_in_transfer()
        assert request.py_kv_transfer_committed_cause == ("error" if peer_failed else None)
        if local_abort:
            # A later client abort reaches the cancellation boundary without a second count.
            harness.coordinator.record_cancelled_transfer_outcome(request)
            harness.coordinator.record_cancelled_transfer_outcome(request)
        assert harness.coordinator.transfer_outcomes == expected
        harness.effects.fail_requests.assert_not_called()

    assert [name for name, _ in group.rank(0).calls] == [name for name, _ in group.rank(1).calls]


@pytest.mark.parametrize("result_already_sent", [False, True])
@pytest.mark.parametrize("pending_write", [False, True])
def test_context_timeout_skew_retains_claims_until_tp_retirement(
    monkeypatch: pytest.MonkeyPatch, result_already_sent: bool, pending_write: bool
) -> None:
    """One expired rank cannot leave the collective loop before its peer retires."""
    now = {"value": 100.0}
    monkeypatch.setattr(transfer_mod.time, "monotonic", lambda: now["value"])

    def _mock_is_disagg_inflight_cancel_enabled() -> bool:
        return False

    monkeypatch.setattr(
        coordinator_mod,
        "is_disagg_inflight_cancel_enabled",
        _mock_is_disagg_inflight_cancel_enabled,
    )
    group = FakeDistGroup(world_size=2, tp_size=2)
    ranks = []
    requests = []
    pending = None
    for rank in range(2):
        request = _context_request()
        # A send without all peers is exempt until three transfer timeouts.
        request.py_kv_transfer_start_time = 96.0 if rank == 0 else 100.0
        request.is_disagg_generation_transmission_in_progress = False
        request.create_response = Mock(return_value=None)
        if pending_write and rank == 1:
            worker, tx, rx, meta, backend_request, status, _ = _native_pair(
                monkeypatch, completes=False
            )
            worker._sender._deliver_kv_to_agent(meta)
            pending = worker, tx, rx, backend_request, status
        else:
            worker = _worker()
            tx = worker.create_tx_session(request)
            tx.send(_sole_piece(tokens=16))
        harness = _harness(worker, request, tx, dist=group.rank(rank))
        harness.transfers.start_transfer(request)
        if not result_already_sent:
            harness.active.append(request)
        harness.effects.fail_requests.side_effect = (
            lambda *_args, active=harness.active, **_kwargs: active.clear()
        )
        ranks.append(harness)
        requests.append(request)

    events = _profile_context_sends(monkeypatch, ranks, requests)
    group.run(lambda rank: ranks[rank].coordinator.check_transfer_timeouts())
    assert [request.py_kv_transfer_timed_out for request in requests] == [True, False]
    group.run(lambda rank: ranks[rank].coordinator.reap_context_sends())
    assert not ranks[0].transceiver.cancel_request(requests[0])
    assert ranks[0].transceiver._send_sessions[401].resources_drained()
    executors = []
    for rank, harness in enumerate(ranks):
        assert 401 in harness.transceiver._send_sessions
        assert harness.transfers.requests_in_transfer() == {401: requests[rank]}
        harness.manager.unpin_blocks_by_id.assert_not_called()
        harness.effects.fail_requests.assert_not_called()
        harness.effects.terminate_request.assert_not_called()
        assert not harness.coordinator._context_cancellation_drains
        executors.append(_assert_transfer_only_progress(harness, group.rank(rank), monkeypatch))

    rx = operation = None
    now["value"] = 104.0
    group.run(lambda rank: ranks[rank].coordinator.check_transfer_timeouts())
    group.run(lambda rank: ranks[rank].coordinator.reap_context_sends())
    assert all(harness.transfers.requests_in_transfer() for harness in ranks)
    assert events == [["trtllm::kv_transfer_submit"]] * 2
    if pending is not None:
        group.run(lambda rank: ranks[rank].coordinator.reap_context_sends())
        worker, tx, rx, backend_request, status = pending
        operation = tx.kv_tasks[0]._physical_operations[0]
        assert operation.request is backend_request and operation.status is status
        for harness in ranks:
            assert 401 in harness.transceiver._send_sessions
            assert harness.transfers.requests_in_transfer()
            harness.manager.unpin_blocks_by_id.assert_not_called()
        assert events == [["trtllm::kv_transfer_submit"]] * 2
        status.is_completed.return_value = True
        worker._sender._poll_in_doubt_transfers(0)
    group.run(lambda rank: ranks[rank].coordinator.reap_context_sends())
    group.run(lambda rank: ranks[rank].coordinator.reap_context_sends())
    if pending is not None:
        assert rx.close()
        assert operation.request is None and operation.status is None

    assert [name for name, _ in group.rank(0).calls] == [name for name, _ in group.rank(1).calls]
    for harness, request in zip(ranks, requests):
        assert not harness.transceiver._send_sessions
        assert not harness.transfers.requests_in_transfer()
        assert harness.transceiver.cancel_request(request)
        harness.manager.unpin_blocks_by_id.assert_called_once_with(91)
        harness.effects.stage_transfer_response.assert_not_called()
        request.create_response.assert_not_called()
        if result_already_sent:
            harness.effects.fail_requests.assert_not_called()
            harness.effects.terminate_request.assert_called_once_with(request)
        else:
            assert request.state == LlmRequestState.DISAGG_TRANS_ERROR
            harness.effects.fail_requests.assert_called_once_with(
                "Error in kv cache transfer for context requests", [request], charge_budget=False
            )
            harness.effects.terminate_request.assert_not_called()

    assert events == [["trtllm::kv_transfer_submit", "trtllm::kv_transfer_failed"]] * 2
    for executor in executors:
        assert not executor._has_pending_context_retirement()
        executor.is_shutdown = True
        assert executor.should_stop_processing


@pytest.mark.parametrize("settles", [False, True])
def test_context_logical_cancel_does_not_wait_for_native_done(
    monkeypatch: pytest.MonkeyPatch, settles: bool
) -> None:
    """Cancellation accepts after submission, retaining roots until DONE or fatal expiry."""
    worker, tx, rx, meta, backend_request, status, _ = _native_pair(monkeypatch, completes=False)
    request = _context_request()
    harness = _harness(worker, request, tx)
    harness.transfers.start_transfer(request)
    handle = TaskHandle(tx, tx.kv_tasks[0], token_end=16)

    def cancel_during_wait() -> bool:
        assert harness.coordinator.request_logical_context_cancellation(request)
        request.state = LlmRequestState.GENERATION_COMPLETE
        assert harness.transfers.requests_in_transfer()[401] is request
        assert not tx.resources_drained()
        return False

    status.wait.side_effect = cancel_during_wait
    worker._sender._deliver_kv_to_agent(meta)
    assert isinstance(handle.poll(), Cancelled)
    harness.coordinator.reap_context_sends()
    harness.effects.terminate_request.assert_not_called()
    harness.manager.unpin_blocks_by_id.assert_not_called()
    operation = tx.kv_tasks[0]._physical_operations[0]
    assert operation.request is backend_request and operation.status is status

    if settles:
        status.is_completed.return_value = True
        worker._sender._poll_in_doubt_transfers(0)
        harness.coordinator.reap_context_sends()
        harness.coordinator.reap_context_sends()
        assert isinstance(handle.poll(), Cancelled)
        assert request.state is LlmRequestState.GENERATION_COMPLETE
        assert operation.request is None and operation.status is None
        harness.manager.unpin_blocks_by_id.assert_called_once_with(91)
        harness.effects.terminate_request.assert_called_once_with(request)
        harness.effects.stage_transfer_response.assert_not_called()
        harness.effects.fail_requests.assert_not_called()
        assert rx.close()
        assert not worker._retirement_watchdog._owners
    else:
        notify = Mock()
        monkeypatch.setattr(worker._retirement_watchdog, "_callback", notify)
        monkeypatch.setattr(worker._retirement_watchdog, "clock", lambda: 11.0)
        worker._retirement_watchdog.progress()
        notify.assert_called_once()
        assert not tx.close() and not rx.close()
        assert harness.transfers.requests_in_transfer()[401] is request
        assert operation.request is backend_request and operation.status is status
        harness.manager.unpin_blocks_by_id.assert_not_called()
        harness.effects.terminate_request.assert_not_called()
