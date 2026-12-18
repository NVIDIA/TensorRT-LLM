# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TRTLLM_DISAGG_BENCHMARK_GEN_ONLY_FENCE_POLL: the gen-only benchmark admits a generation request as a served receive.

A served receive under the overlap loop takes the admission readiness fence from the KV manager and polls it before it
publishes the destination, so admission never waits on it. The ``gen_only_no_context`` benchmark marked the request
transmission-complete at once and left the fence with the KV manager, whose ``prepare_resources`` then waited on it.
With the switch the benchmark takes the fence too and completes the request at the first poll that sees the fence
done -- the points a served receive is published at -- with no transceiver call, since there is no context worker.
"""

from unittest.mock import Mock

import pytest
from coordinator_harness import CoordinatorHarness, TransferRequest

from tensorrt_llm.bindings import LlmRequestState

pytestmark = pytest.mark.cpu_only

_INIT = LlmRequestState.DISAGG_GENERATION_INIT
_RECEIVING = LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS
_COMPLETE = LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE
_POLL_ENV = "TRTLLM_DISAGG_BENCHMARK_GEN_ONLY_FENCE_POLL"


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch) -> None:
    for name in (
        "TRTLLM_DISAGG_BENCHMARK_GEN_ONLY",
        "TRTLLM_DISABLE_KV_CACHE_TRANSFER_OVERLAP",
        _POLL_ENV,
    ):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def gen_only(monkeypatch) -> None:
    monkeypatch.setenv("TRTLLM_DISAGG_BENCHMARK_GEN_ONLY", "1")


@pytest.fixture
def fence_poll(monkeypatch) -> None:
    monkeypatch.setenv(_POLL_ENV, "1")


class _ScriptedEvent:
    """Readiness event stub whose ``query`` answers come from a script; waiting on it is a failure."""

    def __init__(self, *answers: bool) -> None:
        self._answers = list(answers)
        self.queries = 0

    def query(self) -> bool:
        self.queries += 1
        return self._answers.pop(0) if len(self._answers) > 1 else self._answers[0]

    def synchronize(self) -> None:
        raise AssertionError("the admission fence must be polled, never waited on")


def _harness(fences, defer=True) -> CoordinatorHarness:
    h = CoordinatorHarness(defer_unready_gen_receives=defer, kv_transfer_timeout_ms=1000)
    taken = []

    def take(req):
        taken.append(req.py_request_id)
        return fences.get(req.py_request_id)

    h.kv_cache_manager.take_disagg_receive_ready = take
    h.taken_fences = taken
    h.transceiver.abandon_unpublished_receive = Mock(return_value=True)
    return h


def _gen_init(h: CoordinatorHarness, rid: int) -> TransferRequest:
    req = TransferRequest(rid, is_context_only_request=False, state=_INIT)
    h.active.append(req)
    return req


def test_switch_off_keeps_the_benchmark_as_it_was(gen_only) -> None:
    """Without the switch the gen-only benchmark takes no fence and completes the requests at admission."""
    h = _harness({1: _ScriptedEvent(False)})
    req = _gen_init(h, 1)

    h.coordinator.receive_gen_init([req])

    assert h.taken_fences == []
    assert req.state == _COMPLETE
    assert h.transceiver.call_log == []
    assert h.effects.prepared == [[req]]


def test_unready_fence_holds_the_request_until_a_poll_sees_it_done(gen_only, fence_poll) -> None:
    """The fence is taken before resources are prepared, the request waits in transmission (so it is not admitted
    again), and the transfer poll completes it once the fence is done -- without any transceiver call and without
    starting a transfer-timeout clock."""
    fence = _ScriptedEvent(False, False, True)
    h = _harness({1: fence})
    req = _gen_init(h, 1)

    h.coordinator.receive_gen_init([req])

    assert h.taken_fences == [1]
    assert h.effects.prepared == [[req]]
    assert req.state == _RECEIVING

    h.coordinator.poll_gen_transfers()
    assert req.state == _RECEIVING
    h.coordinator.poll_gen_transfers()
    assert req.state == _COMPLETE
    h.coordinator.poll_gen_transfers()

    assert fence.queries == 3
    assert h.transceiver.call_log == []
    assert req.py_kv_transfer_start_time is None
    assert h.effects.failed == []


def test_ready_or_absent_fences_complete_at_admission_in_order(gen_only, fence_poll) -> None:
    """A request whose fence is already done, or that has none, completes in the admission call; an unready one in
    the same batch waits for its own fence."""
    late = _ScriptedEvent(False, True)
    h = _harness({1: _ScriptedEvent(True), 2: late})
    ready, waiting, unfenced = _gen_init(h, 1), _gen_init(h, 2), _gen_init(h, 3)

    h.coordinator.receive_gen_init([ready, waiting, unfenced])

    assert [r.state for r in (ready, waiting, unfenced)] == [_COMPLETE, _RECEIVING, _COMPLETE]
    h.coordinator.publish_ready_gen_receives()
    assert waiting.state == _COMPLETE
    assert h.transceiver.call_log == []


def test_terminated_and_forgotten_waiting_requests_are_dropped_without_a_peer_message(
    gen_only, fence_poll
) -> None:
    """A waiting request that failed or finished, or was freed, leaves the queue and never completes; the benchmark
    has no context peer, so no abandon message is sent."""
    h = _harness({1: _ScriptedEvent(False), 2: _ScriptedEvent(False)})
    failed, freed = _gen_init(h, 1), _gen_init(h, 2)
    h.coordinator.receive_gen_init([failed, freed])

    failed.state = LlmRequestState.DISAGG_TRANS_ERROR
    h.coordinator.forget_request(2)
    h.coordinator.poll_gen_transfers()

    assert failed.state == LlmRequestState.DISAGG_TRANS_ERROR
    assert freed.state == _RECEIVING
    h.transceiver.abandon_unpublished_receive.assert_not_called()
    assert h.transceiver.call_log == []


def test_switch_needs_the_deferred_receive_loop(gen_only, fence_poll) -> None:
    """Outside the overlap loop's deferred receives (no deferral) the switch changes nothing."""
    h = _harness({1: _ScriptedEvent(False)}, defer=False)
    req = _gen_init(h, 1)

    h.coordinator.receive_gen_init([req])

    assert h.taken_fences == []
    assert req.state == _COMPLETE


def test_switch_has_no_effect_on_a_served_receive(monkeypatch) -> None:
    """In serving (no gen-only benchmark) the variable is ignored: the receive is published to the transceiver once
    its fence is ready, exactly as without it."""

    def served() -> list:
        h = _harness({1: _ScriptedEvent(False, True)})
        req = _gen_init(h, 1)
        h.coordinator.receive_gen_init([req])
        h.coordinator.poll_gen_transfers()
        return [list(h.transceiver.call_log), req.state, list(h.taken_fences)]

    without_env = served()
    monkeypatch.setenv(_POLL_ENV, "1")
    with_env = served()

    assert with_env == without_env
    assert "request_and_receive_async:1" in with_env[0]
    assert with_env[1] == _RECEIVING
