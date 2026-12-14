# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The generation side of a KV transfer.

Receive start: ``receive_gen_init`` prepares executor resources for the
admitted gen-init requests and starts their KV receive in the transfer mode
the environment selects. Receive completion: the executor's
``_prepare_disagg_gen_transmission_complete`` prepares the batch, then asks the
coordinator to finish each completed receive before initialising the request
for generation; a received request that the context server's first token
already ends (by the sampler's stop criteria) is closed out before scheduling
by ``_finish_gen_requests_ended_by_first_token``.

Single-rank cases run one ``CoordinatorHarness``; the multi-rank case runs one
per rank over a ``FakeDistGroup``.
"""

import copy
import datetime
import json
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest
import torch
from _torch.pyexecutor.llm_request_factory import make_llm_request
from coordinator_harness import CoordinatorHarness, TransferRequest
from fake_dist import FakeDistGroup

from tensorrt_llm._torch.disaggregation.orchestration.coordinator import (
    DisaggTransferCoordinator,
    NoopDisaggCoordinator,
)
from tensorrt_llm._torch.pyexecutor.adp_iter_stats import ADPIterStatsBuffer
from tensorrt_llm._torch.pyexecutor.disagg_adapter import PyExecutorEffects
from tensorrt_llm._torch.pyexecutor.executor_request_queue import RequestQueueItem
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, LlmResponse
from tensorrt_llm._torch.pyexecutor.py_executor import BatchState, PyExecutor
from tensorrt_llm._torch.pyexecutor.request_delivery import ResponseChannel
from tensorrt_llm._torch.pyexecutor.request_utils import partition_context_for_helix
from tensorrt_llm._torch.pyexecutor.resource_manager import ResourceManagerType
from tensorrt_llm._torch.pyexecutor.scheduler.adp_router import DefaultADPRouter
from tensorrt_llm._torch.pyexecutor.scheduler.scheduler import ScheduledRequests
from tensorrt_llm._torch.pyexecutor.scheduler.waiting_queue import FCFSWaitingQueue
from tensorrt_llm.bindings import LlmRequestState
from tensorrt_llm.bindings import executor as trtllm
from tensorrt_llm.bindings.executor import (
    FinishReason,
    InflightBatchingStats,
    IterationStats,
    RequestStage,
)
from tensorrt_llm.disaggregated_params import DisaggregatedParams

pytestmark = pytest.mark.cpu_only

_GEN_ERROR_MSG = "Error in kv cache transfer for generation requests"
_VOTE_MSG = "Disagg KV cache transfer error"


@pytest.fixture(autouse=True)
def _async_transfer_mode(monkeypatch) -> None:
    """Asynchronous generation transfers unless a test sets a mode knob itself."""
    monkeypatch.delenv("TRTLLM_DISAGG_BENCHMARK_GEN_ONLY", raising=False)
    monkeypatch.delenv("TRTLLM_DISABLE_KV_CACHE_TRANSFER_OVERLAP", raising=False)


@pytest.fixture
def sync_mode(monkeypatch) -> None:
    monkeypatch.setenv("TRTLLM_DISABLE_KV_CACHE_TRANSFER_OVERLAP", "1")


@pytest.fixture
def gen_only_benchmark(monkeypatch) -> None:
    monkeypatch.setenv("TRTLLM_DISAGG_BENCHMARK_GEN_ONLY", "1")


def _gen_init(h: CoordinatorHarness, rid: int) -> TransferRequest:
    """A generation request admitted for receive, registered as active."""
    req = TransferRequest(
        rid, is_context_only_request=False, state=LlmRequestState.DISAGG_GENERATION_INIT
    )
    h.active.append(req)
    return req


def test_nothing_admitted_touches_neither_executor_nor_transceiver() -> None:
    """With no admitted request there is nothing to prepare and no receive to
    start, so no status poll is entered either."""
    h = CoordinatorHarness()

    h.coordinator.receive_gen_init([])

    assert h.effects.history == []
    assert h.transceiver.call_log == []


@pytest.mark.parametrize(
    "mode_env",
    [
        pytest.param({}, id="async"),
        pytest.param({"TRTLLM_DISABLE_KV_CACHE_TRANSFER_OVERLAP": "1"}, id="sync"),
        pytest.param({"TRTLLM_DISAGG_BENCHMARK_GEN_ONLY": "1"}, id="gen_only_benchmark"),
    ],
)
def test_resources_are_prepared_once_before_any_receive_changes_state(
    monkeypatch, mode_env
) -> None:
    """The executor prepares resources for exactly the admitted batch, while
    every request is still in DISAGG_GENERATION_INIT; afterwards no request is
    left in that state, whatever the transfer mode."""
    for name, value in mode_env.items():
        monkeypatch.setenv(name, value)
    h = CoordinatorHarness()
    admitted = [_gen_init(h, 1), _gen_init(h, 2)]
    states_at_prepare = []
    prepare = h.effects.prepare_gen_resources

    def prepare_and_snapshot(requests):
        states_at_prepare.append([req.state for req in requests])
        prepare(requests)

    h.effects.prepare_gen_resources = prepare_and_snapshot

    h.coordinator.receive_gen_init(admitted)

    assert h.effects.prepared == [admitted]
    assert states_at_prepare == [[LlmRequestState.DISAGG_GENERATION_INIT] * 2]
    assert all(req.state != LlmRequestState.DISAGG_GENERATION_INIT for req in admitted)


@pytest.mark.parametrize("timeout_ms", [None, 1000])
def test_async_receive_starts_every_request_then_polls_status_once(clock, timeout_ms) -> None:
    """Every admitted request starts an asynchronous receive; the transfer
    timer is stamped only when a timeout is configured; one status poll
    follows so the receive-side consensus is entered this iteration."""
    h = CoordinatorHarness(kv_transfer_timeout_ms=timeout_ms)
    first, second = _gen_init(h, 1), _gen_init(h, 2)

    h.coordinator.receive_gen_init([first, second])

    assert h.transceiver.call_log == [
        "request_and_receive_async:1",
        "request_and_receive_async:2",
        "check_gen_transfer_status:0",
    ]
    assert [req.state for req in (first, second)] == [
        LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS
    ] * 2
    expected_start = clock["t"] if timeout_ms is not None else None
    assert [req.py_kv_transfer_start_time for req in (first, second)] == [expected_start] * 2
    assert h.effects.failed == []


@pytest.mark.parametrize("outcome", ["complete", "error", "native_complete_after_cancel"])
def test_async_receive_that_settles_immediately_is_reaped_in_the_same_call(outcome) -> None:
    """The trailing status poll picks up a receive that settled as soon as it
    started, so its completion or failure is applied without waiting for the
    next iteration."""
    h = CoordinatorHarness()
    req = _gen_init(h, 1)
    start = h.transceiver.request_and_receive_async

    def start_and_settle(request):
        start(request)
        if outcome == "native_complete_after_cancel":
            request.state = LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE
            h.registry.canceled = [request.py_request_id]
        else:
            h.transceiver.finish_recv(request, outcome)

    h.transceiver.request_and_receive_async = start_and_settle
    h.coordinator.receive_gen_init([req])

    if outcome == "error":
        assert req.state == LlmRequestState.DISAGG_TRANS_ERROR
        assert h.effects.failed == [(_GEN_ERROR_MSG, [req], False)]
        assert h.coordinator.transfer_outcomes == (0, 1, 0)
    else:
        assert req.state == LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE
        assert h.effects.failed == []
        h.coordinator.reap_gen_receives()
        assert h.coordinator.transfer_outcomes == (1, 0, 0)


def test_sync_receive_drains_every_request_before_the_rank_local_error_check(sync_mode) -> None:
    """A blocking receive that fails must not stop the later ones: every
    prepared request leaves DISAGG_GENERATION_INIT, and the failure is reported
    only once all receives have settled. No asynchronous status poll runs."""
    h = CoordinatorHarness()
    failing, following = _gen_init(h, 1), _gen_init(h, 2)
    h.transceiver.script_sync_recv(failing, "error")
    receives_before_fail = []
    fail = h.effects.fail_requests

    def fail_and_snapshot(*args, **kwargs):
        receives_before_fail.append(list(h.transceiver.call_log))
        fail(*args, **kwargs)

    h.effects.fail_requests = fail_and_snapshot

    h.coordinator.receive_gen_init([failing, following])

    assert h.transceiver.call_log == ["request_and_receive_sync:1", "request_and_receive_sync:2"]
    assert receives_before_fail == [h.transceiver.call_log]
    assert failing.state == LlmRequestState.DISAGG_TRANS_ERROR
    assert following.state == LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE
    assert h.effects.failed == [(_GEN_ERROR_MSG, [failing], False)]


def test_sync_receive_failure_under_multi_rank_adp_waits_for_the_synced_vote(sync_mode) -> None:
    """A synchronous receive enters no collective and, under multi-rank ADP,
    reports nothing rank-locally; the failed receive is applied by the next
    synced pass, where every rank votes."""
    group = FakeDistGroup(world_size=2, tp_size=2)
    ranks = [
        CoordinatorHarness(dist=group.rank(rank), enable_attention_dp=True) for rank in range(2)
    ]
    failing, peer = _gen_init(ranks[0], 1), _gen_init(ranks[1], 1)
    ranks[0].transceiver.script_sync_recv(failing, "error")
    admitted = {0: [failing], 1: [peer]}

    group.run(lambda rank: ranks[rank].coordinator.receive_gen_init(admitted[rank]))

    assert [h.dist.calls for h in ranks] == [[], []]
    assert [h.effects.failed for h in ranks] == [[], []]
    assert failing.state == LlmRequestState.DISAGG_TRANS_ERROR
    assert peer.state == LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE

    group.run(lambda rank: ranks[rank].coordinator.handle_errors_synced())

    assert ranks[0].effects.failed == [(_VOTE_MSG, [failing], False)]
    assert ranks[1].effects.failed == [(_VOTE_MSG, [peer], False)]


def _cp_dist(
    peer_failed_ids, *, peer_timeouts=None, enable_attention_dp=False, tp_size=1, pp_size=1
) -> SimpleNamespace:
    """Dist stub for CP rank 0 of N = len(peer_failed_ids) + 1 CP ranks.

    ``peer_failed_ids`` holds one id list per CP peer. ``cp_allgather`` records
    each payload and returns it followed by those lists. Under attention DP,
    ``world_size`` is tp x N x pp so errors wait for the synced vote, and
    ``tp_allgather`` gathers this rank alone; otherwise ``world_size`` is 1 and
    errors fail at once."""

    def cp_allgather(ids, *, small_payload=False):
        dist.gathered.append(ids)
        timeouts = peer_timeouts if peer_timeouts is not None else [[] for _ in peer_failed_ids]
        return [ids, *zip(peer_failed_ids, timeouts)]

    cp_size = len(peer_failed_ids) + 1
    world_size = tp_size * cp_size * pp_size if enable_attention_dp else 1
    dist = SimpleNamespace(
        rank=0,
        tp_size=tp_size,
        pp_size=pp_size,
        cp_size=cp_size,
        world_size=world_size,
        gathered=[],
    )
    dist.cp_allgather = cp_allgather
    dist.tp_allgather = lambda obj: [obj]
    return dist


def test_sync_receive_that_failed_on_a_cp_peer_fails_here_too(sync_mode) -> None:
    """A blocking receive settles on its own rank. A request this CP rank
    received but a CP peer failed is failed here as well, so the helix CP ranks
    keep decoding the same batch; the rest keep their outcome."""
    dist = _cp_dist([[2]])
    h = CoordinatorHarness(dist=dist)
    first, second = _gen_init(h, 1), _gen_init(h, 2)

    h.coordinator.receive_gen_init([first, second])

    assert dist.gathered == [([], [])]
    assert first.state == LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE
    assert second.state == LlmRequestState.DISAGG_TRANS_ERROR
    assert h.effects.failed == [(_GEN_ERROR_MSG, [second], False)]


def test_sync_receive_failure_here_is_shared_with_cp_peers(sync_mode) -> None:
    dist = _cp_dist([[]])
    h = CoordinatorHarness(dist=dist)
    failing, received = _gen_init(h, 1), _gen_init(h, 2)
    h.transceiver.script_sync_recv(failing, "error")

    h.coordinator.receive_gen_init([failing, received])

    assert dist.gathered == [([1], [])]
    assert received.state == LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE
    assert h.effects.failed == [(_GEN_ERROR_MSG, [failing], False)]


@pytest.mark.parametrize("local_timeout", [False, True])
def test_sync_receive_counts_cp_timeout_on_both_ranks(sync_mode, local_timeout) -> None:
    peer_timeouts = [[]] if local_timeout else [[1]]
    dist = _cp_dist(peer_timeouts, peer_timeouts=peer_timeouts)
    h = CoordinatorHarness(dist=dist)
    req = _gen_init(h, 1)
    if local_timeout:
        h.transceiver.script_sync_recv(req, "error")
        req.py_kv_transfer_timed_out = True

    h.coordinator.receive_gen_init([req])

    assert req.state == LlmRequestState.DISAGG_TRANS_ERROR
    assert h.coordinator.transfer_outcomes == (0, 0, 1)


def test_sync_receive_failed_on_a_cp_peer_under_adp_reaches_the_synced_vote(sync_mode) -> None:
    """Under attention DP the error waits for the synced pass, whose vote spans
    only the TP group; the CP gather already put it in error on this CP rank."""
    dist = _cp_dist([[1]], enable_attention_dp=True)
    h = CoordinatorHarness(dist=dist, enable_attention_dp=True)
    req = _gen_init(h, 1)

    h.coordinator.receive_gen_init([req])

    assert req.state == LlmRequestState.DISAGG_TRANS_ERROR
    assert h.effects.failed == []

    h.coordinator.handle_errors_synced()

    assert h.effects.failed == [(_VOTE_MSG, [req], False)]


@pytest.mark.parametrize(
    "tp_size,pp_size,gathers",
    [
        pytest.param(2, 2, False, id="tp2_pp2_skips"),
        pytest.param(1, 2, True, id="tp1_pp2_gathers"),
        pytest.param(2, 1, True, id="tp2_pp1_gathers"),
    ],
)
def test_sync_receive_failure_gather_under_attention_dp_follows_pp_scheduling(
    sync_mode, tp_size, pp_size, gathers
) -> None:
    """Under attention DP with tp_size > 1 the PP loop schedules on each first-stage
    rank, so the CP ranks may hold different requests and cannot share one gather;
    it is skipped there. Every other layout gives the CP ranks the same requests."""
    dist = _cp_dist([[1]], enable_attention_dp=True, tp_size=tp_size, pp_size=pp_size)
    h = CoordinatorHarness(dist=dist, enable_attention_dp=True)
    req = _gen_init(h, 1)

    h.coordinator.receive_gen_init([req])

    assert dist.gathered == ([([], [])] if gathers else [])
    assert req.state == (
        LlmRequestState.DISAGG_TRANS_ERROR
        if gathers
        else LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE
    )


def test_sync_receive_without_cp_does_not_gather(sync_mode) -> None:
    dist = _cp_dist([])
    dist.cp_allgather = Mock(side_effect=AssertionError("no CP peer to gather with"))
    h = CoordinatorHarness(dist=dist)
    req = _gen_init(h, 1)

    h.coordinator.receive_gen_init([req])

    assert req.state == LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE


def test_gen_only_benchmark_marks_requests_complete_without_a_transceiver_call(
    gen_only_benchmark,
) -> None:
    """Without a context worker there is nothing to receive: the requests are
    marked transmission-complete right after their resources are prepared."""
    h = CoordinatorHarness()
    admitted = [_gen_init(h, 1), _gen_init(h, 2)]

    h.coordinator.receive_gen_init(admitted)

    assert [req.state for req in admitted] == [LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE] * 2
    assert h.transceiver.call_log == []
    assert h.effects.prepared == [admitted]
    assert h.effects.failed == []


# -- deferred receive publication ----------------------------------------------


class _ScriptedEvent:
    """Readiness event stub whose ``query`` answers come from a script."""

    def __init__(self, *answers: bool) -> None:
        self._answers = list(answers)
        self.queries = 0

    def query(self) -> bool:
        self.queries += 1
        return self._answers.pop(0) if len(self._answers) > 1 else self._answers[0]

    def synchronize(self) -> None:
        raise AssertionError("a deferred receive fence must be polled, never waited on")


def _deferring_harness(fences, **kwargs) -> CoordinatorHarness:
    """Harness whose coordinator defers receives behind per-request fences.

    ``fences`` maps request id to the event the cache manager hands over;
    requests absent from it get ``None``, i.e. no fence to wait on.
    """
    h = CoordinatorHarness(defer_unready_gen_receives=True, **kwargs)
    taken = []

    def take(req):
        taken.append(req.py_request_id)
        return fences.get(req.py_request_id)

    h.kv_cache_manager.take_disagg_receive_ready = take
    h.taken_fences = taken
    return h


def test_deferred_receive_starts_only_after_its_fence_is_ready(clock) -> None:
    """An unready receive is held, not started; the request still leaves
    DISAGG_GENERATION_INIT so it is not admitted again. The receive starts on
    the first poll that observes the fence ready, and the transfer timer is
    stamped then rather than at admission."""
    fence = _ScriptedEvent(False, True)
    h = _deferring_harness({1: fence}, kv_transfer_timeout_ms=1000)
    req = _gen_init(h, 1)

    h.coordinator.receive_gen_init([req])

    assert h.taken_fences == [1]
    assert h.transceiver.call_log == ["check_gen_transfer_status:0"]
    assert req.state == _RECEIVING
    assert req.py_kv_transfer_start_time is None

    clock["t"] += 5.0
    h.coordinator.poll_gen_transfers()

    assert h.transceiver.call_log == [
        "check_gen_transfer_status:0",
        "request_and_receive_async:1",
        "check_gen_transfer_status:0",
    ]
    assert fence.queries == 2
    assert req.state == _RECEIVING
    assert req.py_kv_transfer_start_time == clock["t"]

    h.coordinator.poll_gen_transfers()

    assert h.transceiver.call_log.count("request_and_receive_async:1") == 1
    assert fence.queries == 2
    assert h.effects.failed == []


def test_deferred_receives_publish_independently_and_in_admission_order() -> None:
    """A ready or fence-less request starts at admission while an unready one
    waits; each starts once, in admission order, as its own fence completes."""
    late = _ScriptedEvent(False, True)
    h = _deferring_harness({1: _ScriptedEvent(True), 2: late})
    first, second, unfenced = _gen_init(h, 1), _gen_init(h, 2), _gen_init(h, 3)

    h.coordinator.receive_gen_init([first, second, unfenced])

    assert h.transceiver.call_log == [
        "request_and_receive_async:1",
        "request_and_receive_async:3",
        "check_gen_transfer_status:0",
    ]

    h.coordinator.poll_gen_transfers()

    assert h.transceiver.call_log[3:] == [
        "request_and_receive_async:2",
        "check_gen_transfer_status:0",
    ]
    assert [req.state for req in (first, second, unfenced)] == [_RECEIVING] * 3


def test_deferred_receives_are_reported_from_admission_until_published() -> None:
    """The transceiver learns the waiting count at admission, before any
    receive starts, and again after each publication pass: its idle-poll skip
    counts a waiting receive as a session on every rank."""
    late = _ScriptedEvent(False, False, True)
    h = _deferring_harness({1: _ScriptedEvent(True), 2: late})
    first, second = _gen_init(h, 1), _gen_init(h, 2)

    h.coordinator.receive_gen_init([first, second])

    # admission (both waiting), then the publication pass that started 1
    assert h.transceiver.deferred_receive_reports == [2, 1]
    assert h.transceiver.call_log[0] == "request_and_receive_async:1"

    h.coordinator.poll_gen_transfers()
    assert h.transceiver.deferred_receive_reports == [2, 1, 1]
    h.coordinator.poll_gen_transfers()
    assert h.transceiver.deferred_receive_reports == [2, 1, 1, 0]
    assert h.transceiver.call_log.count("request_and_receive_async:2") == 1


def test_forgotten_deferred_receive_is_never_published() -> None:
    """A request freed while its receive waits is dropped from the queue, so
    a later ready fence does not start a receive into freed blocks."""
    fence = _ScriptedEvent(False)
    h = _deferring_harness({1: fence})
    req = _gen_init(h, 1)
    h.coordinator.receive_gen_init([req])

    h.coordinator.forget_request(req)
    fence._answers = [True]
    h.coordinator.poll_gen_transfers()

    assert "request_and_receive_async:1" not in h.transceiver.call_log
    assert fence.queries == 1


@pytest.mark.parametrize(
    "terminal_state",
    [LlmRequestState.DISAGG_TRANS_ERROR, LlmRequestState.GENERATION_COMPLETE],
)
def test_deferred_receive_of_a_terminated_request_is_dropped_unpublished(
    terminal_state,
) -> None:
    """A request that failed or finished while its receive waited is removed
    on the next poll without querying its fence or starting the receive. It
    stays active, as it does until the executor's error or completion pass
    retires it, so the drop is decided by the state alone."""
    fence = _ScriptedEvent(False)
    h = _deferring_harness({1: fence})
    req = _gen_init(h, 1)
    h.coordinator.receive_gen_init([req])
    req.state = terminal_state
    fence._answers = [True]

    h.coordinator.poll_gen_transfers()
    h.coordinator.poll_gen_transfers()

    assert "request_and_receive_async:1" not in h.transceiver.call_log
    assert fence.queries == 1
    assert req.state == terminal_state


@pytest.mark.parametrize(
    "mode_env",
    [
        pytest.param({"TRTLLM_DISABLE_KV_CACHE_TRANSFER_OVERLAP": "1"}, id="sync"),
        pytest.param({"TRTLLM_DISAGG_BENCHMARK_GEN_ONLY": "1"}, id="gen_only_benchmark"),
    ],
)
def test_deferral_takes_no_fence_outside_async_transfer_mode(monkeypatch, mode_env) -> None:
    """Deferral applies only to asynchronous receives: in the other modes the
    fence stays with the cache manager, which waits on it itself."""
    for name, value in mode_env.items():
        monkeypatch.setenv(name, value)
    h = _deferring_harness({1: _ScriptedEvent(False)})

    h.coordinator.receive_gen_init([_gen_init(h, 1)])

    assert h.taken_fences == []


def test_without_deferral_no_fence_is_taken_and_receives_start_at_admission() -> None:
    """The default coordinator leaves the fence to the cache manager and
    starts every receive at admission."""
    h = CoordinatorHarness()
    h.kv_cache_manager.take_disagg_receive_ready = Mock()
    req = _gen_init(h, 1)

    h.coordinator.receive_gen_init([req])

    h.kv_cache_manager.take_disagg_receive_ready.assert_not_called()
    assert h.transceiver.call_log[0] == "request_and_receive_async:1"


# -- receive completion -------------------------------------------------------

_COMPLETE = LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE
_RECEIVING = LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS


class _GenRequest(TransferRequest):
    """Generation request stub with the fields the receive tail reads and
    writes; ``events`` (if given) records the first-token writes in order."""

    def __init__(self, rid: int, events=None, **overrides) -> None:
        defaults = dict(
            is_context_only_request=False,
            state=_COMPLETE,
            prompt_len=8,
            context_current_position=0,
            decoding_iter=0,
            py_decoding_iter=0,
            py_draft_tokens=None,
            py_spec_sampling_params=None,
            py_beam_width=1,
            py_seq_slot=None,
            context_phase_params=SimpleNamespace(first_gen_tokens=[40 + rid], draft_tokens=None),
        )
        defaults.update(overrides)
        super().__init__(rid, **defaults)
        self.events = events
        self.new_tokens = []

    @property
    def is_disagg_generation_transmission_complete(self) -> bool:
        # Derived from ``state`` so a request terminated mid-way (e.g. by the
        # executor error path) stops reporting itself as complete.
        return self.state == _COMPLETE

    def add_new_token(self, token: int, beam: int) -> None:
        self.new_tokens.append((token, beam))
        if self.events is not None:
            self.events.append(("token", self.py_request_id))


def _batch(*generation_requests) -> ScheduledRequests:
    batch = ScheduledRequests()
    batch.generation_requests = list(generation_requests)
    return batch


def _received(h: CoordinatorHarness, *requests: "_GenRequest") -> None:
    """Start the requests' receives through the coordinator and complete them."""
    for req in requests:
        req.state = LlmRequestState.DISAGG_GENERATION_INIT
    h.coordinator.receive_gen_init(list(requests))
    for req in requests:
        h.transceiver.finish_recv(req)
    h.coordinator.reap_gen_receives()


def test_completed_gen_receives_reports_only_completed_requests_in_batch_order() -> None:
    """The query picks the requests whose receive the coordinator started and
    that completed, keeps the batch order and changes nothing; a decoding
    request in the batch is not visited, and a finished receive is not
    reported again."""
    h = CoordinatorHarness()
    done_a, done_b = _GenRequest(1), _GenRequest(3)
    receiving = _GenRequest(2, state=LlmRequestState.DISAGG_GENERATION_INIT)
    running = _GenRequest(4, state=LlmRequestState.GENERATION_IN_PROGRESS)
    h.coordinator.receive_gen_init([receiving])
    _received(h, done_b, done_a)
    h.transceiver.call_log.clear()

    batch = _batch(done_a, receiving, done_b, running)
    completed = h.coordinator.completed_gen_receives(batch)

    assert [req.py_request_id for req in completed] == [1, 3]
    assert [req.state for req in (done_a, receiving, done_b, running)] == [
        _COMPLETE,
        _RECEIVING,
        _COMPLETE,
        LlmRequestState.GENERATION_IN_PROGRESS,
    ]
    assert h.transceiver.call_log == []
    assert h.coordinator.try_finish_gen_receive(done_a)
    assert [req.py_request_id for req in h.coordinator.completed_gen_receives(batch)] == [3]


def test_completed_tp_receive_wins_over_one_ranks_timeout() -> None:
    group = FakeDistGroup(world_size=2, tp_size=2)
    ranks = [CoordinatorHarness(dist=group.rank(i), kv_transfer_timeout_ms=1000) for i in range(2)]
    requests = [_GenRequest(1, py_kv_transfer_timed_out=(i == 0)) for i in range(2)]
    for rank, req in zip(ranks, requests):
        rank.active.append(req)

    def handoff(i):
        coordinator = ranks[i].coordinator
        coordinator.poll_gen_transfers()
        assert coordinator.try_finish_gen_receive(requests[i])

    group.run(handoff)
    for rank, req in zip(ranks, requests):
        assert req.state == LlmRequestState.GENERATION_IN_PROGRESS
        assert not req.py_kv_transfer_timed_out
        assert "cancel_request:1" not in rank.transceiver.call_log
        assert not rank.effects.failed


def test_try_finish_gen_receive_hands_a_completed_request_to_generation() -> None:
    """The request leaves the transfer state, its blocks are committed for
    reuse with the position already at the prompt end (the fake transceiver
    asserts that precondition), and the transfer timer fields are cleared."""
    h = CoordinatorHarness()
    req = _GenRequest(1, py_kv_transfer_start_time=5.0, py_kv_transfer_timed_out=True)

    assert h.coordinator.try_finish_gen_receive(req) is True

    assert req.state == LlmRequestState.GENERATION_IN_PROGRESS
    assert req.context_current_position == req.prompt_len
    assert h.transceiver.call_log == ["commit_blocks_for_reuse:1"]
    assert req.py_kv_transfer_start_time is None
    assert req.py_kv_transfer_timed_out is False


@pytest.mark.parametrize(
    "state",
    [
        LlmRequestState.DISAGG_GENERATION_INIT,
        _RECEIVING,
        LlmRequestState.DISAGG_TRANS_ERROR,
        LlmRequestState.GENERATION_COMPLETE,
    ],
)
def test_try_finish_gen_receive_declines_requests_that_did_not_complete(state) -> None:
    """A request that is not transmission-complete is left exactly as it is:
    no state or position change, no reuse commit, timers untouched."""
    h = CoordinatorHarness()
    req = _GenRequest(1, state=state, py_kv_transfer_start_time=5.0, py_kv_transfer_timed_out=True)

    assert h.coordinator.try_finish_gen_receive(req) is False

    assert req.state == state
    assert req.context_current_position == 0
    assert h.transceiver.call_log == []
    assert (req.py_kv_transfer_start_time, req.py_kv_transfer_timed_out) == (5.0, True)


def _executor_over(coordinator: DisaggTransferCoordinator, events: list) -> PyExecutor:
    """Build an executor that runs the receive tail over ``coordinator``.

    Seq-slot preparation, sampler setup, each finish attempt and the
    first-token logprobs step append to ``events`` in call order; the two
    batch-level steps record the request states they observed.
    """
    executor = object.__new__(PyExecutor)
    executor.kv_connector_manager = None
    executor.dense_dwdp_manager = None
    executor._disagg_coordinator = coordinator

    def record_batch(name):
        def _record(batch):
            events.append((name, [req.state for req in batch.context_requests_last_chunk]))

        return _record

    executor.resource_manager = SimpleNamespace(
        resource_managers={
            ResourceManagerType.SEQ_SLOT_MANAGER: SimpleNamespace(
                prepare_resources=record_batch("seq_slot")
            )
        }
    )
    executor.sampler = SimpleNamespace(setup_sampler_step=record_batch("sampler"))
    executor.model_engine = SimpleNamespace()
    executor.draft_model_engine = None
    executor.enable_spec_decode = False
    executor._handle_errors = Mock()

    finish = coordinator.try_finish_gen_receive

    def finish_and_record(req):
        finished = finish(req)
        events.append(("finish", req.py_request_id, finished))
        return finished

    coordinator.try_finish_gen_receive = finish_and_record

    prepend = executor._maybe_prepend_logprobs_and_logits

    def prepend_and_record(req, beam_width):
        events.append(("logprobs", req.py_request_id))
        prepend(req, beam_width)

    executor._maybe_prepend_logprobs_and_logits = prepend_and_record
    return executor


def test_receive_tail_prepares_the_batch_before_finishing_each_request() -> None:
    """Order contract: seq slots and the sampler are prepared for the whole
    batch while its requests are still transmission-complete; only then is
    each completed request finished and initialised for generation, in batch
    order, while a request still receiving is declined and left alone."""
    h = CoordinatorHarness()
    events = []
    executor = _executor_over(h.coordinator, events)
    first, second = _GenRequest(1, events=events), _GenRequest(2, events=events)
    receiving = _GenRequest(3, events=events, state=LlmRequestState.DISAGG_GENERATION_INIT)
    h.coordinator.receive_gen_init([receiving])
    _received(h, first, second)
    h.transceiver.call_log.clear()

    executor._prepare_disagg_gen_transmission_complete(_batch(first, receiving, second))

    assert events == [
        ("seq_slot", [_COMPLETE, _COMPLETE]),
        ("sampler", [_COMPLETE, _COMPLETE]),
        ("finish", 1, True),
        ("token", 1),
        ("logprobs", 1),
        ("finish", 2, True),
        ("token", 2),
        ("logprobs", 2),
    ]
    for req, token in ((first, 41), (second, 42)):
        assert req.state == LlmRequestState.GENERATION_IN_PROGRESS
        assert (req.decoding_iter, req.py_decoding_iter) == (1, 1)
        assert req.py_draft_tokens == []
        assert req.new_tokens == [(token, 0)]
    assert receiving.state == _RECEIVING
    assert receiving.new_tokens == []
    assert h.transceiver.call_log == ["commit_blocks_for_reuse:1", "commit_blocks_for_reuse:2"]
    executor._handle_errors.assert_not_called()


@pytest.mark.parametrize(
    "rejection, ctx_drafts, expected, onehot, temperature",
    [
        (False, [5], [5, 0, 0], False, 1.0),  # a narrower context server: padded
        (True, [5, 6, 7], [5, 6, 7], True, 1.0),  # rejection: drafts kept on the one-hot row
        (True, [5], [5, 0, 0], True, 0.0),  # rejection, greedy request: drafts kept, padded
    ],
)
def test_receive_tail_sets_the_first_draft_tokens(
    rejection, ctx_drafts, expected, onehot, temperature
) -> None:
    """The first step's draft tokens of a received request, through the receive tail: the
    context server's drafts padded to this server's width. Under rejection sampling they are
    verified against the one-hot placeholder row (no proposal row exists on this server),
    which is exact for any fixed draft token."""
    h = CoordinatorHarness()
    events = []
    executor = _executor_over(h.coordinator, events)
    executor.enable_spec_decode = True
    executor.model_engine = SimpleNamespace(
        spec_config=SimpleNamespace(use_rejection_sampling=rejection), max_total_draft_tokens=3
    )
    request = _GenRequest(
        1,
        events=events,
        context_phase_params=SimpleNamespace(first_gen_tokens=[41], draft_tokens=ctx_drafts),
        # Read under rejection sampling to tell a greedy request from a sampled one.
        sampling_config=SimpleNamespace(
            temperature=temperature, top_k=None, top_p=None, min_p=None, seed=None
        ),
    )
    _received(h, request)

    executor._prepare_disagg_gen_transmission_complete(_batch(request))

    assert request.py_draft_tokens == expected
    assert getattr(request, "py_needs_onehot_draft_probs", False) is onehot
    assert request.new_tokens == [(41, 0)]


@pytest.mark.parametrize("coordinator_kind", ["real", "noop"])
def test_receive_tail_does_nothing_without_a_completed_receive(coordinator_kind) -> None:
    """With nothing to finish the batch-level preparation is skipped and no
    request is asked: a receive still in flight is not finished, a request
    that reports itself complete but whose receive this coordinator never
    started is not visited, and the no-op coordinator reports nothing."""
    events = []
    receiving = None
    if coordinator_kind == "real":
        h = CoordinatorHarness()
        coordinator = h.coordinator
        receiving = _GenRequest(2, events=events, state=LlmRequestState.DISAGG_GENERATION_INIT)
        coordinator.receive_gen_init([receiving])
        request = _GenRequest(1, events=events)
    else:
        coordinator = NoopDisaggCoordinator()
        request = _GenRequest(1, events=events)
    executor = _executor_over(coordinator, events)
    batch = _batch(request, receiving) if coordinator_kind == "real" else _batch(request)

    executor._prepare_disagg_gen_transmission_complete(batch)

    assert events == []
    assert request.new_tokens == []
    assert (request.decoding_iter, request.context_current_position) == (0, 0)


def test_receive_tail_does_not_finish_requests_that_sampler_setup_failed() -> None:
    """When sampler setup raises, the executor error path fails and terminates
    the batch's requests; they must not be finished afterwards: no reuse
    commit, no first token, and their terminal state stays. The real
    ``_setup_sampler_step`` runs; only ``_handle_errors`` is replaced, with
    the state change the real one makes."""
    h = CoordinatorHarness()
    events = []
    executor = _executor_over(h.coordinator, events)
    first, second = _GenRequest(1, events=events), _GenRequest(2, events=events)
    _received(h, first, second)
    h.transceiver.call_log.clear()
    executor.active_requests = [first, second]

    def raise_in_sampler(_requests):
        raise RuntimeError("sampler setup failed")

    executor.sampler = SimpleNamespace(setup_sampler_step=raise_in_sampler)

    def terminate_all(error_msg, **_kwargs):
        events.append(("handle_errors", error_msg))
        for req in executor.active_requests:
            req.state = LlmRequestState.GENERATION_COMPLETE
        executor.active_requests = []

    executor._handle_errors = Mock(side_effect=terminate_all)

    executor._prepare_disagg_gen_transmission_complete(_batch(first, second))

    assert events == [
        ("seq_slot", [_COMPLETE, _COMPLETE]),
        ("handle_errors", "sampler setup failed"),
        ("finish", 1, False),
        ("finish", 2, False),
    ]
    assert h.coordinator.completed_gen_receives(_batch(first, second)) == []
    assert [req.state for req in (first, second)] == [LlmRequestState.GENERATION_COMPLETE] * 2
    assert h.transceiver.call_log == []
    assert [req.new_tokens for req in (first, second)] == [[], []]
    assert [req.decoding_iter for req in (first, second)] == [0, 0]


# -- first-token close-out ----------------------------------------------------

_PROMPT = [3, 5, 7, 9, 11, 13, 15, 17]


class _ClosingRequest(_GenRequest):
    """A received generation request with the fields the first-token close-out
    reads; the first token of request ``rid`` is ``40 + rid``. ``prompt`` is
    the part of the prompt this rank holds (a Helix CP rank holds a slice)."""

    def __init__(self, rid: int, max_new_tokens: int = 1, prompt=_PROMPT, **overrides) -> None:
        defaults = dict(
            prompt_len=len(prompt),
            py_max_new_tokens=max_new_tokens,
            py_orig_prompt_len=len(prompt),
            py_end_id=-1,
            py_stop_words_list=None,
            py_first_token_checked=False,
            py_return_generation_logits=False,
            py_use_chunked_generation_logits=False,
            return_perf_metrics=False,
            response=SimpleNamespace(result=SimpleNamespace()),
            cached_tokens=5,
            py_per_pos_drafted=None,
            py_per_pos_accepted=None,
            py_total_draft_tokens=0,
            py_total_accepted_draft_tokens=0,
        )
        defaults.update(overrides)
        super().__init__(rid, **defaults)
        self.prompt = list(prompt)
        self.finished_reason = None
        # Number of tokens each get_tokens_range call copied.
        self.token_reads = []

    def get_num_tokens(self, beam: int) -> int:
        return len(self.prompt) + len(self.new_tokens)

    def get_tokens_range(self, beam: int, begin: int, end: int) -> list:
        tokens = (self.prompt + [token for token, _ in self.new_tokens])[begin:end]
        self.token_reads.append(len(tokens))
        return tokens

    def finish_by(self, reason, beam: int) -> None:
        self.state = LlmRequestState.GENERATION_COMPLETE
        self.finished_reason = (reason, beam)


def _closing_executor(
    coordinator: DisaggTransferCoordinator, active, attention_dp=False, max_seq_len=64, cp_size=1
) -> PyExecutor:
    """Build an executor with mock response and termination sinks."""
    executor = object.__new__(PyExecutor)
    executor.kv_connector_manager = None
    executor.dense_dwdp_manager = None
    executor._disagg_coordinator = coordinator
    executor.active_requests = list(active)
    executor.waiting_queue = FCFSWaitingQueue()
    coordinator._started_gen_receives.update((req.py_request_id, req) for req in active)
    executor.enable_attention_dp = attention_dp
    executor.dist = SimpleNamespace(
        rank=0, cp_size=cp_size, mapping=SimpleNamespace(has_cp_helix=lambda: cp_size > 1)
    )
    executor.kv_cache_transceiver = Mock()
    executor.canceled_req_ids = []
    executor.enable_iter_perf_stats = False
    executor._is_kv_manager_v2 = False
    executor._benchmark_fill_phase_active = False
    executor.iter_counter = 7
    executor.perf_manager = Mock()
    executor.sampler = SimpleNamespace(max_seq_len=max_seq_len)
    executor.should_exclude_last_generation_logits = False
    executor.resource_manager = SimpleNamespace(resource_managers={})
    executor._enqueue_responses = Mock()
    executor._terminate_request = Mock()
    executor._pending_transfer_responses = []
    executor._pending_response_terminations = []
    executor._first_token_timer = None
    return executor


def test_idle_handoff_hooks_do_not_visit_active_decodes() -> None:
    class DecodeBatch(list):
        def __iter__(self):
            raise AssertionError("handoff hook scanned active decodes")

    executor = _closing_executor(CoordinatorHarness().coordinator, [])
    executor.active_requests = DecodeBatch([object()] * 1024)
    assert not executor._cancel_pending_gen_receives()
    executor._finish_gen_requests_ended_by_first_token()


def test_idle_pp_handoff_vote_wakes_for_a_one_stage_timeout() -> None:
    group = FakeDistGroup(world_size=2, tp_size=1)

    def queued_item(rid, request_type):
        return RequestQueueItem(
            rid,
            SimpleNamespace(
                request_type=request_type,
                priority=0,
                num_input_tokens=4,
                py_prompt_trimmed_prefix=0,
            ),
        )

    def run_stage(rank):
        dist = group.rank(rank)
        dist.pp_size = 2
        h = CoordinatorHarness(dist=dist)
        engine = _closing_executor(h.coordinator, [])
        engine._pp_handoff_vote_idle = True
        poll = engine._cancel_pending_gen_receives
        assert not poll(pipeline_parallel=True)
        ctx = RequestQueueItem(
            1, SimpleNamespace(request_type=trtllm.RequestType.REQUEST_TYPE_CONTEXT_ONLY)
        )
        engine._handle_special_queue_items([ctx])
        decoding = _GenRequest(2, state=LlmRequestState.GENERATION_IN_PROGRESS)
        engine.active_requests.append(decoding)
        for _ in range(8):
            assert not poll(pipeline_parallel=True)
        assert not dist.calls

        # The same broadcast reaches both stages before placement. Delaying
        # admission must not put either back to sleep.
        gen = queued_item(3, trtllm.RequestType.REQUEST_TYPE_GENERATION_ONLY)
        ordinary = queued_item(4, trtllm.RequestType.REQUEST_TYPE_CONTEXT_AND_GENERATION)
        engine.waiting_queue.add_requests(engine._handle_special_queue_items([gen, ordinary]))
        assert not poll(pipeline_parallel=True)
        assert not engine._pp_handoff_vote_idle
        assert engine.waiting_queue.pop_request() is gen
        req = _GenRequest(
            3,
            state=(_RECEIVING if rank else LlmRequestState.GENERATION_IN_PROGRESS),
            is_disagg_generation_transmission_in_progress=bool(rank),
        )
        engine.active_requests.append(req)
        h.coordinator._started_gen_receives[3] = req
        assert not poll(pipeline_parallel=True)
        assert not engine._pp_handoff_vote_idle
        req.py_kv_transfer_timed_out = rank == 1
        h.transceiver.cancel_request = lambda _: True
        held = poll(pipeline_parallel=True)
        assert held == {3}
        assert not h.effects.failed
        assert not poll(pipeline_parallel=True, previous_held=held)
        assert len(h.effects.failed) == 1
        assert engine.active_requests == [decoding]
        # Ordinary work is still waiting when the last transfer drains.
        assert engine.waiting_queue.peek_request() is ordinary
        assert not poll(pipeline_parallel=True)
        assert engine._pp_handoff_vote_idle
        votes = len(dist.calls)
        for _ in range(8):
            assert not poll(pipeline_parallel=True)
        assert len(dist.calls) == votes

        # Both see the broadcast, but only one still has the handoff queued.
        # An unknown prompt length excludes it from the queue's load counters.
        new_gen = queued_item(5, trtllm.RequestType.REQUEST_TYPE_GENERATION_ONLY)
        new_gen.request.num_input_tokens = None
        accepted = engine._handle_special_queue_items([new_gen])
        if rank == 1:
            engine.waiting_queue.add_requests(accepted)
        assert not poll(pipeline_parallel=True)
        assert not engine._pp_handoff_vote_idle
        assert len(dist.calls) == votes + 1
        return len(dist.calls)

    assert group.run(run_stage) == [6, 6]


@pytest.mark.parametrize("stop", ["timeout", "cancel"])
def test_pp_handoff_waits_for_every_stage_before_retiring(stop: str) -> None:
    group = FakeDistGroup(world_size=2, tp_size=1)

    def run_stage(rank):
        dist = group.rank(rank)
        dist.pp_size = 2
        h = CoordinatorHarness(dist=dist)
        req = _ClosingRequest(
            7, state=_RECEIVING, is_disagg_generation_transmission_in_progress=True
        )
        other = _ClosingRequest(8, max_new_tokens=12)
        executor = _closing_executor(h.coordinator, [req, other])
        req.finish_by_reason = Mock()
        # Stage zero expires locally. An abort on the other stage, when present,
        # takes precedence and must pass each stage's own cancellation checks.
        req.py_kv_transfer_timed_out = rank == 0
        if stop == "cancel" and rank == 1:
            executor.canceled_req_ids.append(req.py_request_id)
        safe = rank == (1 if stop == "cancel" else 0)
        h.transceiver.cancel_request = lambda request: rank == 0 or safe
        executor._try_cancel_request = lambda request: safe
        held = set()
        for _ in range(2):
            held = executor._cancel_pending_gen_receives(pipeline_parallel=True, previous_held=held)
            assert held == {7}
            assert executor._requests_excluding(held) == [other]
            assert not h.effects.failed and not executor._pending_response_terminations
            # A terminal context token becoming available in the meantime
            # cannot cause a second finish while the receive is held.
            req.state = _COMPLETE
            executor._finish_gen_requests_ended_by_first_token(held)
            assert req.new_tokens == []
        safe = True
        assert not executor._cancel_pending_gen_receives(pipeline_parallel=True, previous_held=held)
        assert executor.active_requests == [other]
        assert not executor._cancel_pending_gen_receives(pipeline_parallel=True)
        if stop == "cancel":
            req.finish_by_reason.assert_called_once_with(FinishReason.CANCELLED)
            assert executor._pending_response_terminations == [req]
            assert not h.effects.failed
        else:
            assert len(h.effects.failed) == 1
            assert not executor._pending_response_terminations

    group.run(run_stage)


def test_close_out_ends_a_single_token_request_at_its_first_token() -> None:
    """A received request with max_new_tokens 1 gets the context server's first
    token and finishes by LENGTH before scheduling: its blocks are committed for
    reuse, one terminal response carrying the request's cached tokens is
    buffered with its termination for the synchronized flush, and it leaves
    active_requests, so no decode step appends a second token. A longer
    request, one still receiving and a beam-search request keep the regular
    path untouched."""
    h = CoordinatorHarness()
    single = _ClosingRequest(1)
    longer = _ClosingRequest(2, max_new_tokens=8)
    receiving = _ClosingRequest(3, state=_RECEIVING)
    beams = _ClosingRequest(4, py_beam_width=2)
    untouched = (longer, receiving, beams)
    executor = _closing_executor(h.coordinator, [single, *untouched])

    executor._finish_gen_requests_ended_by_first_token()

    assert single.new_tokens == [(41, 0)]
    assert single.finished_reason == (FinishReason.LENGTH, 0)
    assert single.state_at_response_creation == LlmRequestState.GENERATION_COMPLETE
    assert (single.decoding_iter, single.py_decoding_iter) == (1, 1)
    assert single.draft_tokens == []
    assert single.response.result.cached_tokens == 5
    assert executor._pending_transfer_responses == [(1, single.response)]
    assert executor._pending_response_terminations == [single]
    executor._enqueue_responses.assert_not_called()
    executor._terminate_request.assert_not_called()
    assert h.transceiver.call_log == ["commit_blocks_for_reuse:1"]
    assert executor.active_requests == list(untouched)
    assert [req.state for req in untouched] == [_COMPLETE, _RECEIVING, _COMPLETE]
    assert all(req.new_tokens == [] and req.finished_reason is None for req in untouched)


@pytest.mark.parametrize(
    ("overrides", "max_seq_len", "reason"),
    [
        pytest.param({"max_new_tokens": 8}, 9, FinishReason.LENGTH, id="fills_max_seq_len"),
        pytest.param(
            {"max_new_tokens": 8, "py_stop_words_list": [[99], [41]]},
            64,
            FinishReason.STOP_WORDS,
            id="single_token_stop_word",
        ),
        pytest.param(
            {"max_new_tokens": 8, "py_stop_words_list": [[99], [17, 41]]},
            64,
            FinishReason.STOP_WORDS,
            id="stop_word_ending_the_prompt",
        ),
        pytest.param({"max_new_tokens": 8, "py_end_id": 41}, 64, FinishReason.END_ID, id="end_id"),
        pytest.param(
            {"max_new_tokens": 1, "py_stop_words_list": [[41]]},
            64,
            FinishReason.LENGTH,
            id="length_before_stop_words",
        ),
    ],
)
def test_close_out_applies_the_sampler_stop_criteria_in_order(
    overrides, max_seq_len, reason
) -> None:
    """The first token ends the request under the checks and order of
    handle_stop_criteria (END_ID, LENGTH including max_seq_len, STOP_WORDS,
    with stop words matched across the prompt tail), so the result equals
    aggregated serving's."""
    h = CoordinatorHarness()
    req = _ClosingRequest(1, **overrides)
    executor = _closing_executor(h.coordinator, [req], max_seq_len=max_seq_len)

    executor._finish_gen_requests_ended_by_first_token()

    assert req.finished_reason == (reason, 0)
    assert req.new_tokens == [(41, 0)]
    assert executor.active_requests == []
    assert executor._pending_response_terminations == [req]


@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param({"max_new_tokens": 2}, id="limit_not_reached"),
        pytest.param(
            {"max_new_tokens": 8, "py_stop_words_list": [[42], [15, 41]]},
            id="no_stop_word_ends_at_the_token",
        ),
        pytest.param({"max_new_tokens": 8, "py_end_id": 2}, id="other_end_id"),
    ],
)
def test_close_out_leaves_requests_the_first_token_does_not_end(overrides) -> None:
    """Without a stop the request stays on the regular path: no reuse commit,
    no first token, nothing buffered and no timestamp taken."""
    h = CoordinatorHarness()
    req = _ClosingRequest(1, **overrides)
    executor = _closing_executor(h.coordinator, [req])

    executor._finish_gen_requests_ended_by_first_token()

    assert (req.state, req.new_tokens, req.finished_reason) == (_COMPLETE, [], None)
    assert executor.active_requests == [req]
    assert executor._pending_transfer_responses == []
    assert h.transceiver.call_log == []
    executor.perf_manager.get_timestamp.assert_not_called()


def test_close_out_leaves_parked_failures_and_cancellations_to_their_paths() -> None:
    """A request with a parked transfer failure is left for the parked-failure
    sweep and a cancelled one for the cancellation path, so neither reaches the
    client as a success."""
    h = CoordinatorHarness()
    parked = _ClosingRequest(1)
    cancelled = _ClosingRequest(2)
    executor = _closing_executor(h.coordinator, [parked, cancelled])
    executor._transfer_held_failures = {id(parked): (parked, _GEN_ERROR_MSG)}
    executor.canceled_req_ids = [2]

    executor._finish_gen_requests_ended_by_first_token()

    assert [req.new_tokens for req in (parked, cancelled)] == [[], []]
    assert executor.active_requests == [parked, cancelled]
    assert executor._pending_transfer_responses == []
    assert h.transceiver.call_log == []


def test_close_out_does_not_depend_on_the_rank_local_timeout_flag() -> None:
    """Each rank checks the transfer deadline on its own clock, so a completed
    receive can be flagged timed out on one rank only. Both ranks close it out
    alike, as the regular receive path schedules it on both, and finishing the
    receive clears the flag."""
    requests = []
    for timed_out in (True, False):
        h = CoordinatorHarness()
        req = _ClosingRequest(1, py_kv_transfer_timed_out=timed_out)
        executor = _closing_executor(h.coordinator, [req])

        executor._finish_gen_requests_ended_by_first_token()

        assert executor.active_requests == []
        requests.append(req)

    assert [req.finished_reason for req in requests] == [(FinishReason.LENGTH, 0)] * 2
    assert [req.py_kv_transfer_timed_out for req in requests] == [False, False]


def test_close_out_leaves_requests_to_a_connector_that_moves_kv() -> None:
    """A connector that moves KV is handed a finished request's blocks on the
    batch path only, so its requests stay on that path."""
    h = CoordinatorHarness()
    req = _ClosingRequest(1)
    executor = _closing_executor(h.coordinator, [req])
    executor.kv_connector_manager = SimpleNamespace(capacity_only=False)

    executor._finish_gen_requests_ended_by_first_token()

    assert (req.state, req.new_tokens, req.finished_reason) == (_COMPLETE, [], None)
    assert executor.active_requests == [req]
    assert h.transceiver.call_log == []


def test_close_out_runs_beside_a_capacity_only_connector() -> None:
    """A capacity-only connector moves no KV, so it does not stop the close-out."""
    h = CoordinatorHarness()
    req = _ClosingRequest(1)
    executor = _closing_executor(h.coordinator, [req])
    executor.kv_connector_manager = SimpleNamespace(capacity_only=True)

    executor._finish_gen_requests_ended_by_first_token()

    assert req.finished_reason == (FinishReason.LENGTH, 0)
    assert executor.active_requests == []


_HELIX_CP_SIZE = 2
_HELIX_TOKENS_PER_BLOCK = 4


@pytest.mark.parametrize(
    "prompt_len",
    [
        # Blocks 0 and 2 (6 tokens, including the prompt's tail) on rank 0, block 1 on rank 1.
        pytest.param(10, id="uneven_slices"),
        # One block, all on rank 0; rank 1 holds no token.
        pytest.param(3, id="empty_rank"),
    ],
)
@pytest.mark.parametrize(
    ("max_new_tokens", "max_seq_len_margin", "stop_words", "reason"),
    [
        pytest.param(1, 8, None, FinishReason.LENGTH, id="max_new_tokens"),
        # KV cache manager V1 bounds a rank's slice by max_seq_len, so a full
        # prompt longer than it is admitted; the limit is left to decode.
        pytest.param(8, -2, None, None, id="full_prompt_beyond_max_seq_len"),
        pytest.param(8, 8, None, None, id="no_stop"),
        pytest.param(8, 8, "multi_token", FinishReason.STOP_WORDS, id="multi_token_stop_word"),
        pytest.param(8, 8, "mixed", FinishReason.STOP_WORDS, id="single_token_word_in_mixed_list"),
    ],
)
def test_close_out_decides_alike_on_every_helix_rank(
    prompt_len, max_new_tokens, max_seq_len_margin, stop_words, reason
) -> None:
    """Under Helix each CP rank holds its own slice of the prompt, possibly an
    empty one, and every rank must decide the same way or one would schedule
    a request another closed out. The decision gives the aggregated result:
    max_new_tokens counts generated tokens, max_seq_len is left to the decode
    steps, and a stop word ending at the first token is matched against the
    prompt tail every rank keeps; the request's stop words are not modified."""
    prompt = list(range(100, 100 + prompt_len))
    words = {
        None: None,
        "multi_token": [[prompt[-1], 41]],
        "mixed": [[prompt[-1], 41], [41]],
    }[stop_words]
    # What merge_helix_requests keeps on every rank for these words.
    prompt_tail = [prompt[-1]] if stop_words else []
    slice_lens = []
    outcomes = []
    for cp_rank in range(_HELIX_CP_SIZE):
        local_prompt, _, _, _ = partition_context_for_helix(
            np.array(prompt), cp_rank, _HELIX_CP_SIZE, _HELIX_TOKENS_PER_BLOCK
        )
        slice_lens.append(len(local_prompt))
        req = _ClosingRequest(
            1,
            max_new_tokens,
            prompt=local_prompt,
            py_stop_words_list=copy.deepcopy(words),
            py_helix_prompt_tail=prompt_tail,
        )
        executor = _closing_executor(
            CoordinatorHarness().coordinator,
            [req],
            max_seq_len=prompt_len + max_seq_len_margin,
            cp_size=_HELIX_CP_SIZE,
        )

        executor._finish_gen_requests_ended_by_first_token()

        outcomes.append((req.finished_reason, req.py_stop_words_list))

    assert len(set(slice_lens)) == _HELIX_CP_SIZE, "slices must differ for this case"
    expected_reason = None if reason is None else (reason, 0)
    assert outcomes == [(expected_reason, words)] * _HELIX_CP_SIZE


def test_close_out_checks_a_waiting_request_once_from_the_prompt_tail() -> None:
    """A received request whose first token does not end it may wait several
    iterations for a slot; its verdict cannot change, so it is checked once,
    and a multi-token stop word reads only the prompt tail it can span, not
    the whole prompt."""
    h = CoordinatorHarness()
    req = _ClosingRequest(1, max_new_tokens=8, py_stop_words_list=[[99, 98, 97]])
    executor = _closing_executor(h.coordinator, [req])

    for _ in range(3):
        executor._finish_gen_requests_ended_by_first_token()

    assert req.token_reads == [2]
    assert (req.state, req.finished_reason) == (_COMPLETE, None)
    assert executor.active_requests == [req]


def test_close_out_needs_a_kv_cache_transceiver() -> None:
    """Without a transceiver no request receives KV, so the check does not
    run on an aggregated executor."""
    h = CoordinatorHarness()
    req = _ClosingRequest(1)
    executor = _closing_executor(h.coordinator, [req])
    executor.kv_cache_transceiver = None

    executor._finish_gen_requests_ended_by_first_token()

    assert (req.state, req.new_tokens, req.finished_reason) == (_COMPLETE, [], None)
    assert executor.active_requests == [req]


def _native_received_request(rid: int, **request_options) -> LlmRequest:
    """C++-backed generation-only request whose KV receive has completed; the
    context server's first token is 100."""
    request = make_llm_request(
        rid, trtllm.RequestType.REQUEST_TYPE_GENERATION_ONLY, **request_options
    )
    request.state = _COMPLETE
    return request


def _flushing_executor(coordinator: DisaggTransferCoordinator, active, rank: int = 0) -> PyExecutor:
    """``_closing_executor`` whose synchronized flush enqueues responses and
    terminates requests for real; only the sampler and resource release are mocks."""
    executor = _closing_executor(coordinator, active)
    del executor._enqueue_responses
    del executor._terminate_request
    executor.dist = SimpleNamespace(
        rank=rank, cp_size=1, mapping=SimpleNamespace(tp_group=[rank], has_cp_helix=lambda: False)
    )
    executor.gather_all_responses = False
    executor._response_channel = ResponseChannel()
    executor._maybe_record_hang_diagnostic_phase = Mock()
    executor._disagg_pp_termination_handler = None
    executor._prefetched_request_ids = set()
    executor.sampler = SimpleNamespace(max_seq_len=64, release_request=Mock())
    executor.resource_manager = SimpleNamespace(resource_managers={}, free_resources=Mock())
    executor.model_engine = SimpleNamespace()
    executor.draft_model_engine = None
    return executor


@pytest.mark.parametrize(
    ("max_tokens", "stop_words", "reason"),
    [
        pytest.param(1, None, FinishReason.LENGTH, id="max_tokens_1"),
        pytest.param(8, [[100]], FinishReason.STOP_WORDS, id="stop_word"),
    ],
)
def test_close_out_of_a_native_request_responds_and_releases_once(
    max_tokens, stop_words, reason
) -> None:
    """On the C++-backed request the client gets exactly one final response
    whose only generated token is the context server's first token (100),
    with the finish reason aggregated serving reports, and the request's
    resources are released exactly once."""
    request = _native_received_request(
        1,
        max_tokens=max_tokens,
        stop_words=stop_words,
        output_config=trtllm.OutputConfig(exclude_input_from_output=True),
    )
    h = CoordinatorHarness()
    executor = _flushing_executor(h.coordinator, [request])

    executor._finish_gen_requests_ended_by_first_token()
    executor._flush_pending_transfer_responses()
    executor._flush_pending_transfer_responses()

    (response,) = executor._response_channel.responses[1]
    assert response.result.is_final
    result = response.result.get_result()
    assert result.output_token_ids == [[100]]
    assert result.finish_reasons == [reason]
    assert executor.active_requests == []
    assert h.transceiver.call_log == ["commit_blocks_for_reuse:1"]
    executor.sampler.release_request.assert_called_once_with(request)
    executor.resource_manager.free_resources.assert_called_once_with(request)


@pytest.mark.parametrize("backend_failure", [True, False], ids=["transfer_error", "healthy_abort"])
def test_pp_abort_preserves_the_drained_transfer_outcome(backend_failure: bool) -> None:
    group = FakeDistGroup(world_size=2, tp_size=1)

    def run_stage(rank):
        dist = group.rank(rank)
        dist.pp_size = 2
        h = CoordinatorHarness(dist=dist)
        req = _native_received_request(7)
        h.transceiver.request_and_receive_async(req)
        if backend_failure and rank == 1:
            # Recovery latches the outcome before the abort. The status poll
            # reports it only once the destination writer has drained.
            h.transceiver.finish_recv(req, "error")
        executor = _flushing_executor(h.coordinator, [req], rank=rank)
        assert executor.resource_manager is not None
        free_resources = executor.resource_manager.free_resources
        assert isinstance(free_resources, Mock)
        executor.kv_cache_transceiver = h.transceiver
        executor._fatal_error = None
        h.registry.active_requests = lambda: executor.active_requests
        h.registry.canceled = executor.canceled_req_ids
        h.effects.fail_requests = PyExecutorEffects(executor).fail_requests
        writer_drained = rank == 0
        cancel = h.transceiver.cancel_request
        h.transceiver.cancel_request = lambda request: writer_drained and cancel(request)
        executor.canceled_req_ids.append(7)

        held = set()
        for _ in range(2):
            held = executor._cancel_pending_gen_receives(pipeline_parallel=True, previous_held=held)
            executor._flush_pending_transfer_responses()
            assert held == {7}
            assert executor.active_requests == [req]
            assert not executor._response_channel.responses.get(7)
            free_resources.assert_not_called()

        writer_drained = True
        h.coordinator.reap_gen_receives()
        if backend_failure and rank == 1:
            assert req.state == LlmRequestState.DISAGG_TRANS_ERROR
        assert not executor._response_channel.responses.get(7)
        for _ in range(2):
            held = executor._cancel_pending_gen_receives(pipeline_parallel=True, previous_held=held)
            assert not held
            h.coordinator.reap_gen_receives()
            executor._flush_pending_transfer_responses()
        assert not executor.canceled_req_ids and not executor.active_requests
        free_resources.assert_called_once_with(req)
        return list(executor._response_channel.responses.get(7, ()))

    root_responses, peer_responses = group.run(run_stage)
    assert not peer_responses
    (response,) = root_responses
    if backend_failure:
        assert response.error_msg == _GEN_ERROR_MSG
    else:
        assert not response.has_error()
        assert response.result.get_result().finish_reasons == [FinishReason.CANCELLED]


def _closed_out_response(request: LlmRequest) -> LlmResponse:
    """The single response a native ``request`` gets when its first token ends it."""
    executor = _flushing_executor(CoordinatorHarness().coordinator, [request])
    executor._finish_gen_requests_ended_by_first_token()
    executor._flush_pending_transfer_responses()
    (response,) = executor._response_channel.responses[request.py_request_id]
    return response


def test_close_out_reports_when_the_request_was_scheduled() -> None:
    """A scheduled request gets its first scheduled time at seq slot
    assignment; a request finished at its first token gets one too, so serving
    can compute its queue and inference times."""
    request = _native_received_request(
        1, max_tokens=1, output_config=trtllm.OutputConfig(return_perf_metrics=True)
    )

    response = _closed_out_response(request)

    timing = response.result.get_result().request_perf_metrics.timing_metrics
    assert timing.first_scheduled_time > datetime.timedelta(0)


def test_close_out_returns_the_first_token_logits_without_a_forward() -> None:
    """Non-streaming generation logits are moved to host storage after a
    forward; with none following, the first token's logits prepended from the
    context server still reach the client."""
    first_gen_logits = torch.arange(8, dtype=torch.float32).reshape(1, 8)
    request = _native_received_request(
        1, max_tokens=1, output_config=trtllm.OutputConfig(return_generation_logits=True)
    )
    request.py_disaggregated_params = DisaggregatedParams(first_gen_logits=[first_gen_logits])

    response = _closed_out_response(request)

    assert torch.equal(response.result.generation_logits.reshape(-1), first_gen_logits.reshape(-1))


def test_close_out_commits_kv_cache_stats_before_the_response() -> None:
    """KV cache manager V2 commits a request's allocation stats from its
    scheduled batch; a request finished at its first token is never scheduled,
    so they are committed before its response, which reports them."""
    h = CoordinatorHarness()
    events = []
    req = _ClosingRequest(1)
    executor = _closing_executor(h.coordinator, [req])
    executor._is_kv_manager_v2 = True
    executor.kv_cache_manager = SimpleNamespace(
        commit_scheduled_kv_cache_stats=lambda batch: events.append(
            ("commit_stats", [request.py_request_id for request in batch.all_requests()])
        )
    )
    create_response = executor._create_first_token_terminal_response

    def create_and_record(request, batch_token_time):
        events.append(("response", request.py_request_id))
        return create_response(request, batch_token_time)

    executor._create_first_token_terminal_response = create_and_record

    executor._finish_gen_requests_ended_by_first_token()

    assert events == [("commit_stats", [1]), ("response", 1)]


def test_first_token_finishes_count_as_benchmark_fill_progress() -> None:
    """In benchmark-disagg fill, a completed receive whose first token ends
    the request leaves active_requests before the fill gate looks for
    completed receives; it still counts as progress, once."""
    h = CoordinatorHarness()
    executor = _closing_executor(h.coordinator, [_ClosingRequest(1)])
    executor._benchmark_fill_phase_active = True
    executor._benchmark_first_token_finished_ids = set()
    executor._benchmark_completed_gen_transfer_ids = set()

    executor._finish_gen_requests_ended_by_first_token()

    assert executor.active_requests == []
    assert executor._benchmark_gen_transfer_made_progress() is True
    assert executor._benchmark_gen_transfer_made_progress() is False


def test_first_token_finishes_after_the_benchmark_fill_are_not_recorded() -> None:
    """Once the fill completes the gate stops polling, so later first-token
    finishes are not recorded for it and the record does not grow for the
    rest of the run."""
    h = CoordinatorHarness()
    executor = _closing_executor(h.coordinator, [_ClosingRequest(1)])
    executor.is_benchmark_disagg = True
    executor._benchmark_fill_phase_active = False
    executor._benchmark_first_token_finished_ids = set()

    executor._finish_gen_requests_ended_by_first_token()

    assert executor.active_requests == []
    assert executor._benchmark_first_token_finished_ids == set()


def _stats_executor(coordinator: DisaggTransferCoordinator, active) -> PyExecutor:
    """``_closing_executor`` with iteration and request stats on, sampling every
    iteration; each record reaches ``_append_iter_stats``, a mock."""
    executor = _closing_executor(coordinator, active)
    executor.enable_iter_perf_stats = True
    executor.enable_iter_req_stats = True
    executor.iter_perf_stats_interval = 1
    executor._pending_num_new_active_requests = 0
    executor._pending_num_completed_requests = 0
    executor._has_close_outs_pending_iter_stats = False
    executor._pending_close_out_requests = []
    executor._latest_host_step_time_ms = None
    executor._latest_prev_device_step_time_ms = None
    executor._latest_kv_iter_stats = None
    executor.executor_request_queue = SimpleNamespace(
        get_request_queue=lambda: SimpleNamespace(queue=[])
    )

    def update_iter_stats(stats, _iter_latency_ms, num_completed_requests, *_args, **_kwargs):
        stats.num_completed_requests = num_completed_requests
        return stats

    executor._update_iter_stats = update_iter_stats
    executor._append_iter_stats = Mock()
    return executor


def _recorded(executor: PyExecutor) -> list:
    """(completed count, final requestStats entries) of every record, the
    entries as (request id, generated tokens)."""
    return [
        (
            call.args[0].num_completed_requests,
            sorted(
                (stat.id, stat.num_generated_tokens)
                for stat in call.args[1]
                if stat.stage == RequestStage.GENERATION_COMPLETE
            ),
        )
        for call in executor._append_iter_stats.call_args_list
    ]


def test_close_outs_are_reported_once_when_no_batch_follows() -> None:
    """Requests closed out at their first token run no batch, so the iteration
    that closed them out records them: the completed count and each request's
    final requestStats entry, exactly once even with no further request."""
    h = CoordinatorHarness()
    requests = [_native_received_request(rid, max_tokens=1) for rid in (1, 2)]
    executor = _stats_executor(h.coordinator, requests)

    executor._finish_gen_requests_ended_by_first_token()
    # The closing iteration, then an idle one.
    for _ in range(2):
        executor._process_close_out_iter_stats(IterationStats(), 0.0)

    assert _recorded(executor) == [(2, [(1, 1), (2, 1)])]


def test_close_outs_ride_on_a_batch_record_without_double_counting() -> None:
    """A batch record of the same iteration carries the close-out next to the
    batch's own finished request, each counted once and each with one final
    requestStats entry; no separate record follows."""
    h = CoordinatorHarness()
    executor = _stats_executor(h.coordinator, [_native_received_request(1, max_tokens=1)])
    batch_finished = make_llm_request(3, trtllm.RequestType.REQUEST_TYPE_CONTEXT_AND_GENERATION)

    executor._finish_gen_requests_ended_by_first_token()
    executor._process_iter_stats(
        [batch_finished],
        executor.active_requests,
        BatchState(
            scheduled_requests=ScheduledRequests(),
            sample_state=Mock(),
            iter_start_time=0.0,
            iter_stats=IterationStats(),
            iter_id=7,
        ),
    )
    executor._process_close_out_iter_stats(IterationStats(), 0.0)

    assert _recorded(executor) == [(2, [(1, 1), (3, 0)])]


def test_close_outs_in_an_unsampled_iteration_get_no_request_stats_entry() -> None:
    """With iter_perf_stats_interval > 1, a request that finishes in a skipped
    iteration gets no requestStats entry; a request its first token finished
    in one follows the same rule, while its completion is still counted."""
    h = CoordinatorHarness()
    executor = _stats_executor(h.coordinator, [_native_received_request(1, max_tokens=1)])
    executor.iter_perf_stats_interval = 2  # iteration 7 is skipped
    executor._get_new_active_requests_queue_latency = lambda: 0.0
    executor._get_init_iter_stats = lambda _num_new, _latency: IterationStats()

    executor._finish_gen_requests_ended_by_first_token()
    # No request is left, so the skipped iteration emits a drain record.
    executor._process_close_out_iter_stats(None, 0.0)

    assert _recorded(executor) == [(1, [])]


@pytest.mark.parametrize(("rank", "reports"), [(0, True), (1, False)])
def test_close_outs_are_reported_by_rank0_under_attention_dp(rank, reports) -> None:
    """Under attention DP the exported completion counts and requestStats are
    rank 0's, the other ranks' rows carrying zero, so only rank 0 queues a
    record for its close-outs."""
    h = CoordinatorHarness()
    executor = _stats_executor(h.coordinator, [_native_received_request(1, max_tokens=1)])
    executor.enable_attention_dp = True
    executor.dist.rank = rank
    executor._adp_iter_stats = Mock()

    executor._finish_gen_requests_ended_by_first_token()
    executor._process_close_out_iter_stats(IterationStats(), 0.0)

    assert executor._adp_iter_stats.queue.called is reports
    executor._append_iter_stats.assert_not_called()


def _adp_stats_rank(
    group: FakeDistGroup, rank: int, pending_iters: tuple, helix_cp: bool = False
) -> PyExecutor:
    """Bare attention-DP executor on fake rank ``rank`` holding queued iteration
    stats for ``pending_iters``; fanned-out rows reach ``_append_stats_rows``,
    a mock."""
    executor = object.__new__(PyExecutor)
    executor.kv_connector_manager = None
    executor.dense_dwdp_manager = None
    executor.enable_iter_perf_stats = executor.enable_attention_dp = True

    executor.disable_overlap_scheduler = True
    executor.dist = group.rank(rank)
    executor.dist.has_cp_helix = helix_cp
    if helix_cp:
        # FakeDist has no CP group. A collective over every fake rank stands in
        # for the CP one: both need ranks outside the TP group.
        def cp_allgather_int64(values) -> np.ndarray:
            executor.dist.allreduce(0)
            return np.asarray([values], dtype=np.int64)

        executor.dist.cp_allgather_int64 = cp_allgather_int64
    executor.adp_router = DefaultADPRouter(executor.dist)
    executor._adp_iter_stats = ADPIterStatsBuffer()
    executor._append_stats_rows = Mock()
    for iter_id in pending_iters:
        stats = IterationStats()
        stats.iter = iter_id
        stats.inflight_batching_stats = InflightBatchingStats()
        executor._adp_iter_stats.queue(stats, is_rank0=rank == 0)
    return executor


def _exchange_and_publish_adp_stats(executor: PyExecutor, idle_wait_follows: bool) -> None:
    """The rank-state exchange of ``_fetch_new_requests`` and the publishing after it."""
    states = executor.adp_router.gather_all_rank_states(
        [], iter_stats_payload=executor._adp_iter_stats.next_payload(), iter_stats_enabled=True
    )
    executor._publish_adp_iter_stats(states, idle_wait_follows=idle_wait_follows)


def _published_adp_rows(executor: PyExecutor) -> list:
    """(iteration, attention-DP rank) of every stats row ``executor`` appended."""
    rows = [
        json.loads(row)
        for appended in executor._append_stats_rows.call_args_list
        for row in appended.args[0]
    ]
    return [(row["iter"], row["attentionDpRank"]) for row in rows]


@pytest.mark.parametrize(
    ("idle_wait_follows", "published", "exchanges"),
    [
        # Iteration 7: one exchange to reach rank 1, one to fan out. Iteration 8
        # the same, and a last exchange shows rank 0 has nothing left.
        pytest.param(True, [(7, 0), (7, 1), (8, 0), (8, 1)], 5, id="before_an_idle_wait"),
        # The next iterations' exchanges carry them on.
        pytest.param(False, [], 1, id="with_requests_still_live"),
    ],
)
def test_adp_close_out_stats_are_published_before_the_idle_wait(
    idle_wait_follows, published, exchanges
) -> None:
    """Requests finished at their first token run no batch, so only rank 0
    queues their iteration stats, and such a record needs one more exchange
    than the one that carried it. When the fleet goes idle the ranks finish
    those exchanges first, in step, so the stats do not wait for the next
    request; under load no exchange is added."""
    group = FakeDistGroup(world_size=2, tp_size=2)
    executors = [
        _adp_stats_rank(group, 0, pending_iters=(7, 8)),
        _adp_stats_rank(group, 1, pending_iters=()),
    ]

    group.run(lambda rank: _exchange_and_publish_adp_stats(executors[rank], idle_wait_follows))

    assert _published_adp_rows(executors[0]) == published
    executors[1]._append_stats_rows.assert_not_called()
    assert [len(executor.dist.calls) for executor in executors] == [exchanges] * 2
    pending = [executor._adp_iter_stats.next_payload() is not None for executor in executors]
    assert pending == [not idle_wait_follows] * 2


def test_adp_idle_stats_exchanges_do_not_wait_for_helix_cp_peers() -> None:
    """Under helix CP every TP group exchanges its own iteration stats, and only
    rank 0's group holds a record for requests finished at their first token.
    The other group has nothing pending and goes on to the idle wait, so the
    extra exchanges of rank 0's group must not enter a CP collective."""
    # Fake ranks 0-1 are rank 0's TP group, fake ranks 2-3 the other one.
    group = FakeDistGroup(world_size=4, tp_size=2)
    executors = [
        _adp_stats_rank(group, rank, pending_iters=(7,) if rank == 0 else (), helix_cp=True)
        for rank in range(4)
    ]

    group.run(lambda rank: _exchange_and_publish_adp_stats(executors[rank], True))

    assert _published_adp_rows(executors[0]) == [(7, 0), (7, 1)]
    tp_exchanges = [
        sum(collective == "tp_allgather" for collective, _ in executor.dist.calls)
        for executor in executors
    ]
    # Rank 0's group: one exchange to reach its peer, one to fan out, one that
    # shows rank 0 has nothing left.
    assert tp_exchanges == [3, 3, 1, 1]


def test_close_out_rebuilds_derived_cache_state_before_committing_blocks() -> None:
    """As in the regular receive tail, the cache state the generation side
    derives from the imported KV is rebuilt before the blocks enter the reuse
    tree, where another request could read them."""
    h = CoordinatorHarness()
    events = []
    commit = h.transceiver.commit_blocks_for_reuse

    def commit_and_record(req):
        events.append(("commit", req.py_request_id))
        commit(req)

    h.transceiver.commit_blocks_for_reuse = commit_and_record
    req = _ClosingRequest(1)
    executor = _closing_executor(h.coordinator, [req])
    kv_cache_manager = SimpleNamespace(
        rebuild_disagg_imported_cache=lambda requests: events.append(
            ("rebuild", [request.py_request_id for request in requests])
        )
    )
    executor.resource_manager = SimpleNamespace(
        resource_managers={ResourceManagerType.KV_CACHE_MANAGER: kv_cache_manager}
    )

    executor._finish_gen_requests_ended_by_first_token()

    assert events == [("rebuild", [1]), ("commit", 1)]


def test_close_out_response_carries_the_prepended_first_token_logits() -> None:
    """The terminal response is also the first-token response, so the logits
    prepended from the context server are snapshotted past
    exclude_last_generation_logits, as the first-token response path does."""
    h = CoordinatorHarness()
    logits = object()
    req = _ClosingRequest(1, py_result=SimpleNamespace(get_latest_logits_unexcluded=lambda: logits))
    executor = _closing_executor(h.coordinator, [req])
    executor._has_prepended_logits = lambda _req: True

    executor._finish_gen_requests_ended_by_first_token()

    assert req.response.result.generation_logits is logits


def test_close_out_under_attention_dp_waits_for_the_synchronized_flush() -> None:
    """Under attention DP only one rank may close a request out. Its response
    and termination wait for _flush_pending_transfer_responses, where every
    rank, with or without a close-out, enters the response gather once."""
    closed = _ClosingRequest(1)
    waiting = _ClosingRequest(2, max_new_tokens=8)
    executors = [
        _closing_executor(CoordinatorHarness().coordinator, [req], attention_dp=True)
        for req in (closed, waiting)
    ]
    executors[1].dist.rank = 1

    for executor in executors:
        executor._finish_gen_requests_ended_by_first_token()
    entered_before_flush = [executor._enqueue_responses.called for executor in executors]
    for executor in executors:
        executor._flush_pending_transfer_responses()

    assert entered_before_flush == [False, False]
    assert executors[0]._enqueue_responses.call_args_list == [call([(1, closed.response)])]
    assert executors[1]._enqueue_responses.call_args_list == [call([])]
    executors[0]._terminate_request.assert_called_once_with(closed)
    executors[1]._terminate_request.assert_not_called()
    assert [executor.active_requests for executor in executors] == [[], [waiting]]
