# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Behavior tests for the coordinator's send / reap / timeout / cancel paths.

The coordinator runs against the contract fake transceiver, a real
``AsyncTransferManager`` and a stateful fake of the executor effects, so every
assertion is about request state, transfer ownership and what the executor
was asked to do -- not about which internal method was called.
"""

import threading
import weakref
from contextlib import nullcontext
from types import MethodType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from coordinator_harness import CoordinatorHarness as _Harness
from coordinator_harness import TransferRequest as _Request
from fake_dist import FakeDistGroup

from tensorrt_llm._torch.disaggregation import transceiver as transceiver_module
from tensorrt_llm._torch.disaggregation.base.transfer import SessionStatus, WaitResult
from tensorrt_llm._torch.disaggregation.kv_cache_transceiver import (
    CtxTransferStatus,
    GenTransferStatus,
)
from tensorrt_llm._torch.disaggregation.native.transfer import Receiver
from tensorrt_llm._torch.disaggregation.orchestration import coordinator as coordinator_module
from tensorrt_llm._torch.disaggregation.transceiver import KvCacheTransceiverV2
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, LlmRequestType, SamplingConfig
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm._torch.pyexecutor.request_utils import RequestBroadcaster
from tensorrt_llm._torch.pyexecutor.sampler.finish_reasons import (
    FinishReasonsHandler,
    _StopWordAllocation,
)
from tensorrt_llm._torch.pyexecutor.scheduler.scheduler_v2 import KVCacheV2Scheduler
from tensorrt_llm.bindings import LlmRequestState
from tensorrt_llm.bindings.executor import ContextPhaseParams
from tensorrt_llm.llmapi.llm_args import CapacitySchedulerPolicy

pytestmark = pytest.mark.cpu_only


# -- sending -----------------------------------------------------------------


def test_send_pins_blocks_before_the_final_slice_leaves() -> None:
    """The slice must not be sent before the request's blocks are committed to
    the reuse tree and pinned; otherwise the peer could read blocks that get
    recycled under it."""
    h = _Harness()
    pinned_at_send = []
    original_send = h.transceiver.respond_and_send_async

    def send_and_record(req):
        pinned_at_send.append(h.in_transfer(req))
        original_send(req)

    h.transceiver.respond_and_send_async = send_and_record
    req = _Request(1)

    h.send(req)

    assert pinned_at_send == [True]
    assert req.state == LlmRequestState.DISAGG_CONTEXT_TRANS_IN_PROGRESS


def test_send_stamps_the_timeout_clock_only_when_a_timeout_is_configured(clock) -> None:
    timed = _Harness(kv_transfer_timeout_ms=1000)
    untimed = _Harness(kv_transfer_timeout_ms=None)
    req_timed, req_untimed = _Request(1), _Request(2)

    timed.send(req_timed)
    untimed.send(req_untimed)

    assert req_timed.py_kv_transfer_start_time == clock["t"]
    assert req_untimed.py_kv_transfer_start_time is None


def test_send_releases_the_index_slot_on_the_target_and_draft_kv_managers() -> None:
    """Forward is done once the final slice is sent, so the IndexMapper slot is
    released on every KV manager that has one; the draft manager is optional
    and a manager without index slots is skipped."""
    draft = Mock(spec=["release_index_slot"])
    h = _Harness(draft_kv_cache_manager=draft)
    h.kv_cache_manager.release_index_slot = Mock()
    req = _Request(1)

    h.send(req)

    h.kv_cache_manager.release_index_slot.assert_called_once_with(1)
    draft.release_index_slot.assert_called_once_with(1)
    assert h.in_transfer(req)


@pytest.mark.parametrize(
    ("bridge_enabled", "has_inflight", "releases_claim"),
    [(True, False, True), (True, True, False), (False, False, False)],
)
def test_bridge_rejection_releases_the_claim_only_without_a_physical_owner(
    bridge_enabled: bool, has_inflight: bool, releases_claim: bool
) -> None:
    """The FP4 MLA bridge may reject a send before any transfer session exists.
    Only then is there no physical accessor for the reap to poll, so the claim
    is released on the spot; a rejection with a live session, or a failure
    without the bridge, stays claimed until the reap and the error path."""
    h = _Harness(kv_transfer_timeout_ms=1000)
    h.transceiver._fp4_mla_bridge_enabled = bridge_enabled
    h.transceiver.has_inflight_transfer = lambda _req: has_inflight
    h.transceiver.respond_and_send_async = lambda req: setattr(
        req, "state", LlmRequestState.DISAGG_TRANS_ERROR
    )
    req = _Request(1)
    h.active.append(req)

    h.send(req)

    assert h.in_transfer(req) is not releases_claim
    assert (req.py_kv_transfer_start_time is None) is releases_claim
    assert h.active == [req]
    assert h.effects.terminated == []


def test_send_skips_requests_that_must_not_send() -> None:
    """Cancelled, unfinished, user-cancel-pending and retired-session requests
    all stay out of the transfer manager and never reach the transceiver."""
    h = _Harness()
    h.registry.canceled = [4]
    cancelled = _Request(2, is_finished_due_to_cancellation=True)
    unfinished = _Request(3, is_context_finished=False)
    cancel_pending = _Request(4)
    retired = _Request(5)
    h.transceiver.has_retired_send_session = lambda req: req is retired

    h.send(cancelled, unfinished, cancel_pending, retired)

    assert h.transfers.requests_in_transfer() == {}
    assert h.transceiver.call_log == []


# -- reaping context sends ---------------------------------------------------


@pytest.mark.parametrize(
    "outcome",
    [
        "success",
        "local_cancel",
        "legacy_peer_cancel",
        "owned_peer_cancel",
        "peer_cancel_with_backend_failure",
        "backend_error",
        "native_timeout",
    ],
)
def test_settled_send_releases_blocks_and_terminates_a_departed_request(outcome) -> None:
    """A request already out of active_requests (PP>1 early path) terminates
    exactly once when its send settles."""
    h = _Harness()
    req = _Request(1)
    h.send(req)
    if outcome == "local_cancel":
        h.coordinator._context_cancellation_drains.add(req.py_request_id)
        h.transceiver.finish_send(req, outcome="error")
    elif outcome == "success":
        h.transceiver.finish_send(req)
    elif outcome in ("backend_error", "native_timeout"):
        h.registry.canceled = [req.py_request_id]
        req.kv_cache_transfer_timed_out = outcome == "native_timeout"
        h.transceiver.finish_send(req, outcome="error")
    else:
        errors = [req.py_request_id] if outcome == "owned_peer_cancel" else []
        h.transceiver.check_context_transfer_status = Mock(
            return_value=CtxTransferStatus(
                [],
                errors,
                (req.py_request_id,),
                (req.py_request_id,) if outcome == "peer_cancel_with_backend_failure" else (),
            )
        )

    h.coordinator.reap_context_sends(0)

    assert h.coordinator.transfer_outcomes == (
        int(outcome == "success"),
        int(outcome in ("backend_error", "peer_cancel_with_backend_failure")),
        int(outcome == "native_timeout"),
    )
    assert not h.in_transfer(req)
    h.kv_cache_manager.unpin_blocks_by_id.assert_called_once_with(1)
    assert h.effects.terminated == [req]
    assert h.effects.staged_responses == []


@pytest.mark.parametrize("polled_before_completion", [False, True])
def test_native_send_completion_preserves_observed_deadline(polled_before_completion) -> None:
    h = _Harness()
    req = _Request(1)
    h.send(req)
    req.py_kv_transfer_start_time = 0.0
    if polled_before_completion:
        h.coordinator._flag_transfer_timeout(req, "context", 10, current_time=0.011)
    req.kv_cache_transfer_timed_out = True
    h.transceiver.finish_send(req)
    h.coordinator.reap_context_sends()

    assert h.coordinator.transfer_outcomes == (0, 0, 1)
    assert not h.in_transfer(req)
    assert h.effects.terminated == [req]


def test_fast_completion_of_an_active_request_stages_its_response_first() -> None:
    """A send that completes before the response pass ran: the response is
    created while the request is still TRANS_IN_PROGRESS (C++ createResult
    requires it), staged for the synchronized flush, and termination waits
    for that flush."""
    h = _Harness()
    response = SimpleNamespace(result=SimpleNamespace(cached_tokens=None, ctx_usage=None))
    req = _Request(1, response=response, cached_tokens=5)
    h.active.append(req)
    h.send(req)
    h.transceiver.finish_send(req)

    h.coordinator.reap_context_sends(0)

    assert req.state_at_response_creation == LlmRequestState.DISAGG_CONTEXT_TRANS_IN_PROGRESS
    assert response.result.cached_tokens == 5
    assert h.effects.staged_responses == [(1, response, req)]
    assert h.effects.terminated == []
    assert h.active == []
    assert not h.in_transfer(req)


def test_fast_completion_publishes_current_sampler_counters() -> None:
    h = _Harness()
    request = LlmRequest(
        request_id=1,
        input_tokens=[1, 2, 3],
        max_new_tokens=4,
        sampling_config=SamplingConfig(1),
        is_streaming=True,
        llm_request_type=LlmRequestType.LLMREQUEST_TYPE_CONTEXT_ONLY,
        context_phase_params=ContextPhaseParams([4], 1, None, None, None, None),
    )
    request.state = LlmRequestState.GENERATION_IN_PROGRESS
    request.add_new_tokens([4])
    request.py_decoding_iter = 1
    request.py_draft_tokens = [7, 8]
    request.py_per_pos_drafted[0] = 2
    request.py_per_pos_accepted[0] = 1
    request.py_total_draft_tokens = 2
    request.py_total_accepted_draft_tokens = 1
    assert request.decoding_iter == 0
    h.active.append(request)
    h.send(request)
    h.transceiver.finish_send(request)

    h.coordinator.reap_context_sends(0)

    ((request_id, response, terminate_after_publish),) = h.effects.staged_responses
    assert request_id == request.py_request_id
    assert terminate_after_publish is request
    assert response.result.get_result().decoding_iter == 1
    assert request.draft_tokens == [7, 8]
    assert response.result.per_pos_drafted[0] == 2
    assert response.result.per_pos_accepted[0] == 1
    assert response.result.spec_dec_totals == (1, 2)


def test_fast_completion_without_a_response_terminates_immediately() -> None:
    h = _Harness()
    req = _Request(1, response=None)
    h.active.append(req)
    h.send(req)
    h.transceiver.finish_send(req)

    h.coordinator.reap_context_sends(0)

    assert h.effects.terminated == [req]
    assert h.effects.staged_responses == []
    assert h.active == []


def test_failed_send_releases_its_claim_but_leaves_the_request_to_the_error_path() -> None:
    """The transfer ends (blocks unpinned) and the still-active request is
    handed to the executor's error path as a context failure; the reap itself
    terminates nothing."""
    h = _Harness()
    req = _Request(1)
    h.active.append(req)
    h.send(req)
    h.transceiver.finish_send(req, outcome="error")

    h.coordinator.reap_context_sends(0)

    assert req.state == LlmRequestState.DISAGG_TRANS_ERROR
    assert h.active == [req]
    assert not h.in_transfer(req)
    assert h.effects.terminated == []
    assert h.effects.staged_responses == []
    assert h.effects.failed == [("Error in kv cache transfer for context requests", [req], False)]


def test_failure_reported_after_release_is_kept_for_the_synced_error_pass() -> None:
    """An error id the manager no longer knows cannot be applied locally; it is
    handed to the next synchronized error pass exactly once."""
    h = _Harness()
    status = SimpleNamespace(completed_request_ids=[], error_request_ids=[9])
    h.transceiver.check_context_transfer_status = lambda at_least, mark_complete=False: status

    h.coordinator.reap_context_sends(0)

    assert h.coordinator.take_pending_context_failures() == {9}
    assert h.coordinator.take_pending_context_failures() == set()


def test_send_completion_does_not_release_a_claim_the_connector_still_holds() -> None:
    """Transceiver and KV connector share one refcount per request; the
    request is released only when the last owner lets go."""
    h = _Harness()
    req = _Request(1)
    h.send(req)
    h.transfers.start_transfer(req)  # the connector's claim
    h.transceiver.finish_send(req)

    h.coordinator.reap_context_sends(0)

    assert h.in_transfer(req)
    h.kv_cache_manager.unpin_blocks_by_id.assert_not_called()
    assert h.effects.terminated == []

    h.coordinator.release_transfer(req)  # the connector finishes

    assert not h.in_transfer(req)
    assert h.effects.terminated == [req]


@pytest.mark.parametrize(
    "observed_during_receive", [False, True], ids=["clean-cancel", "observed-deadline"]
)
def test_connector_save_after_a_cancelled_receive_has_no_transfer_deadline(
    clock, observed_during_receive: bool
) -> None:
    """Only the receive's own deadline counts; connector save time after a cancel does not."""
    h = _Harness(kv_transfer_timeout_ms=1000)
    req = _Request(
        1,
        is_context_only_request=False,
        state=LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS,
        is_disagg_generation_transmission_in_progress=True,
        py_kv_transfer_start_time=clock["t"],
    )
    h.active.append(req)
    if observed_during_receive:
        clock["t"] += 1.5
        h.coordinator.check_transfer_timeouts()
        assert req.py_kv_transfer_timed_out
    # A client abort finishes the request: the executor's cancellation path counts
    # an observed timeout and clears the flag, but the receive clock stays set.
    req.py_kv_transfer_timed_out = False
    req.is_disagg_generation_transmission_in_progress = False
    req.is_finished = req.is_finished_due_to_cancellation = True
    h.active.remove(req)
    h.transfers.start_transfer(req)  # The KV connector accepts an asynchronous save.

    clock["t"] += 10.0
    for _ in range(2):
        h.coordinator.check_transfer_timeouts()
        h.coordinator.reap_context_sends(0)

    assert h.coordinator.transfer_outcomes == ((0, 0, 1) if observed_during_receive else (0, 0, 0))
    assert not req.py_kv_transfer_timed_out
    assert h.in_transfer(req)
    h.kv_cache_manager.unpin_blocks_by_id.assert_not_called()
    # A late outcome vote can still flag the retired receive; the save's claim stays.
    req.py_kv_transfer_timed_out = True
    h.coordinator.reap_context_sends(0)
    assert h.in_transfer(req)
    h.kv_cache_manager.unpin_blocks_by_id.assert_not_called()
    h.coordinator.release_transfer(req)  # The connector reports the save.
    assert not h.in_transfer(req)
    h.kv_cache_manager.unpin_blocks_by_id.assert_called_once_with(1)


def test_legacy_timeout_cancels_and_releases_a_queued_send(clock) -> None:
    """Without in-flight cancellation a timed-out send that the transceiver can
    cancel is released from the manager at once."""
    h = _Harness(kv_transfer_timeout_ms=1000)
    req = _Request(1)
    h.send(req)
    clock["t"] += 2.0
    h.coordinator.check_transfer_timeouts()
    assert req.py_kv_transfer_timed_out

    h.coordinator.reap_context_sends(0)

    assert "cancel_request:1" in h.transceiver.call_log
    assert req.state == LlmRequestState.DISAGG_CONTEXT_COMPLETE
    assert req.py_kv_transfer_start_time is None
    assert not h.in_transfer(req)
    assert h.effects.terminated == [req]


def test_inflight_cancel_keeps_ownership_until_the_transceiver_reports(
    inflight_cancel, clock
) -> None:
    """With in-flight cancellation the send is cancelled once and stays owned
    by the transceiver until it reports the terminal state."""
    h = _Harness(kv_transfer_timeout_ms=1000, supports_inflight_cancellation=True)
    req = _Request(1)
    h.send(req)
    clock["t"] += 2.0
    h.coordinator.check_transfer_timeouts()

    h.coordinator.reap_context_sends(0)
    h.coordinator.reap_context_sends(0)

    assert h.transceiver.call_log.count("cancel_request:1") == 1
    assert h.in_transfer(req)
    assert req.state == LlmRequestState.DISAGG_CONTEXT_TRANS_IN_PROGRESS
    assert h.effects.terminated == []


# -- reaping generation receives ---------------------------------------------


def test_remote_cancellation_of_a_receive_fails_the_request_unless_the_user_cancelled() -> None:
    h = _Harness()
    remote, user = (
        _Request(1, is_context_only_request=False),
        _Request(2, is_context_only_request=False),
    )
    h.active.extend([remote, user])
    h.registry.canceled = [2]
    h.transceiver.request_and_receive_async(remote)
    h.transceiver.request_and_receive_async(user)
    h.transceiver.cancel_recv_remotely(remote)
    h.transceiver.cancel_recv_remotely(user)

    h.coordinator.reap_gen_receives(0)

    assert h.coordinator.transfer_outcomes == (0, 1, 0)
    assert remote.state == LlmRequestState.DISAGG_TRANS_ERROR
    assert user.state == LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS
    assert h.effects.failed == [
        ("Error in kv cache transfer for generation requests", [remote], False)
    ]


def test_gen_reap_leaves_error_handling_to_the_consensus_path_under_inflight_cancel(
    inflight_cancel,
) -> None:
    h = _Harness(supports_inflight_cancellation=True)
    h.active.append(
        _Request(1, is_context_only_request=False, state=LlmRequestState.DISAGG_TRANS_ERROR)
    )

    h.coordinator.reap_gen_receives(0)

    assert h.effects.failed == []


# -- timeouts ----------------------------------------------------------------


@pytest.mark.parametrize("reporting", ["native", "unsupported", "failed"])
def test_timeout_check_flags_both_directions(clock, monkeypatch, reporting: str) -> None:
    h = _Harness(kv_transfer_timeout_ms=1000)
    ctx = _Request(1)
    h.send(ctx)
    gen = _Request(
        2,
        is_context_only_request=False,
        is_disagg_generation_transmission_in_progress=True,
        py_kv_transfer_start_time=clock["t"],
    )
    fresh = _Request(
        3,
        is_context_only_request=False,
        is_disagg_generation_transmission_in_progress=True,
        py_kv_transfer_start_time=clock["t"] + 1.5,
    )
    h.active.extend([gen, fresh])
    describe = Mock(return_value="progress_at_observation=tx")
    if reporting != "unsupported":
        if reporting == "failed":
            describe.side_effect = RuntimeError("snapshot failed")
        h.transceiver._describe_transfer_timeout = describe
    warning = Mock()
    monkeypatch.setattr(coordinator_module.logger, "warning", warning)
    h.coordinator.check_transfer_timeouts()
    describe.assert_not_called()
    warning.assert_not_called()
    clock["t"] += 2.0

    h.coordinator.check_transfer_timeouts()

    assert ctx.py_kv_transfer_timed_out
    assert gen.py_kv_transfer_timed_out
    assert not fresh.py_kv_transfer_timed_out
    assert ctx.py_kv_transfer_start_time == gen.py_kv_transfer_start_time == clock["t"] - 2.0
    assert h.in_transfer(ctx)
    h.coordinator.check_transfer_timeouts()
    assert warning.call_count == 2
    messages = [call.args[0] for call in warning.call_args_list]
    assert messages[0].startswith("Observed timeout on context request 1")
    assert messages[1].startswith("Observed timeout on generation request 2")
    assert all("deadline_owner=executor_request" in message for message in messages)
    expected = {
        "native": "progress_at_observation=tx",
        "unsupported": "unavailable(transceiver)",
        "failed": "unavailable(snapshot_failed)",
    }[reporting]
    assert all(expected in message for message in messages)
    assert describe.call_count == (0 if reporting == "unsupported" else 2)


@pytest.mark.parametrize("cancel_receives", [False, True])
def test_timeout_checks_preserve_per_request_and_per_sweep_clocks(
    inflight_cancel, monkeypatch, cancel_receives: bool
) -> None:
    h = _Harness(kv_transfer_timeout_ms=1000, supports_inflight_cancellation=True)
    first = _receiving(h, 1, started_at=100.0)
    second = _receiving(h, 2, started_at=100.0)
    now = Mock(side_effect=[101.0, 101.5])
    monkeypatch.setattr(coordinator_module.time, "monotonic", now)

    if cancel_receives:
        h.coordinator._cancel_timed_out_gen_transfers()
    else:
        h.coordinator.check_transfer_timeouts()

    # Equality does not expire the deadline. Receive cancellation uses one
    # timestamp per sweep; the general check samples each request separately.
    assert not first.py_kv_transfer_timed_out
    assert second.py_kv_transfer_timed_out is (not cancel_receives)
    assert now.call_count == (1 if cancel_receives else 2)
    assert first.py_kv_transfer_start_time == second.py_kv_transfer_start_time == 100.0


def test_post_batch_timeout_check_is_gated_on_an_inflight_context_send(clock) -> None:
    """The post-batch call sites keep their historical gate: with no context
    send in flight they do not flag anything, generation included."""
    h = _Harness(kv_transfer_timeout_ms=1000)
    gen = _Request(
        2,
        is_context_only_request=False,
        is_disagg_generation_transmission_in_progress=True,
        py_kv_transfer_start_time=clock["t"],
    )
    h.active.append(gen)
    clock["t"] += 2.0

    h.coordinator.check_transfer_timeouts(only_with_context_sends=True)
    assert not gen.py_kv_transfer_timed_out

    h.send(_Request(1))
    h.coordinator.check_transfer_timeouts(only_with_context_sends=True)
    assert gen.py_kv_transfer_timed_out


def test_context_timeout_does_not_count_the_wait_for_the_peer_to_ask(clock) -> None:
    """Nothing is written until the generation peer asks, and under load its
    request can queue past the timeout; that wait must not expire the send
    (nvbugs/6621362). Once the peer has asked, the transfer gets the full
    budget."""
    h = _Harness(kv_transfer_timeout_ms=1000)
    h.transceiver.context_transfer_is_waiting_for_peer = lambda req: True
    req = _Request(1)
    h.send(req)
    clock["t"] += 2.0

    h.coordinator.check_transfer_timeouts()
    assert not req.py_kv_transfer_timed_out

    peer_ready_at = clock["t"]
    h.transceiver.context_transfer_is_waiting_for_peer = lambda req: False
    h.transceiver.context_transfer_peer_ready_time = lambda req: peer_ready_at
    clock["t"] += 0.5
    h.coordinator.check_transfer_timeouts()
    assert not req.py_kv_transfer_timed_out

    clock["t"] += 1.0
    h.coordinator.check_transfer_timeouts()
    assert req.py_kv_transfer_timed_out


def test_context_transfer_is_timed_from_when_its_peers_asked(clock) -> None:
    """Peers that ask between two checks start the transfer clock themselves.

    The check may first see the send only after the peers asked, e.g. after a
    long executor iteration; the time before they asked is still not charged.
    """
    h = _Harness(kv_transfer_timeout_ms=1000)
    req = _Request(1)
    h.send(req)
    peer_ready_at = clock["t"] + 2.5
    h.transceiver.context_transfer_peer_ready_time = lambda req: peer_ready_at
    clock["t"] += 3.0

    h.coordinator.check_transfer_timeouts()
    assert not req.py_kv_transfer_timed_out

    clock["t"] += 0.6
    h.coordinator.check_transfer_timeouts()
    assert req.py_kv_transfer_timed_out


def test_context_send_whose_peer_never_asks_still_times_out(clock) -> None:
    """The deadline is the only thing that ends a send whose peer never asks,
    so the peer wait is bounded."""
    h = _Harness(kv_transfer_timeout_ms=1000)
    h.transceiver.context_transfer_is_waiting_for_peer = lambda req: True
    req = _Request(1)
    h.send(req)
    ceiling_s = coordinator_module._CTX_PEER_WAIT_TIMEOUT_MULTIPLIER * 1.0

    clock["t"] += ceiling_s
    h.coordinator.check_transfer_timeouts()
    assert not req.py_kv_transfer_timed_out

    clock["t"] += 1.5
    h.coordinator.check_transfer_timeouts()
    assert req.py_kv_transfer_timed_out


def test_timeout_check_is_inert_without_a_configured_timeout(clock) -> None:
    h = _Harness(kv_transfer_timeout_ms=None)
    req = _Request(1)
    h.send(req)
    req.py_kv_transfer_start_time = clock["t"] - 1e6

    h.coordinator.check_transfer_timeouts()

    assert not req.py_kv_transfer_timed_out


def test_timed_out_requests_fail_inline_without_multi_rank_adp() -> None:
    h = _Harness(enable_attention_dp=False, world_size=2)
    a, b = _Request(1), _Request(2)

    h.coordinator.fail_timed_out([a, b])

    assert h.effects.failed == [
        ("Request 1 timed out", [a], False),
        ("Request 2 timed out", [b], False),
    ]


def test_timed_out_requests_under_adp_fail_only_at_the_synced_drain() -> None:
    """Under multi-rank ADP the error response enters a collective, so it is
    deferred until every rank drains together; a rank with nothing pending
    still votes and follows the peer's decision."""
    h = _Harness(enable_attention_dp=True, world_size=2)
    req = _Request(1)
    h.dist.tp_allgather_int64.return_value = Mock(any=lambda: True)

    h.coordinator.fail_timed_out([req])
    assert h.effects.failed == []

    h.coordinator.handle_timeouts_synced()

    h.dist.tp_allgather_int64.assert_called_once_with([True])
    assert h.effects.failed == [("Request timed out (KV transfer)", [req], False)]

    # The buffer was drained: the next vote carries nothing.
    h.dist.tp_allgather_int64.return_value = Mock(any=lambda: False)
    h.coordinator.handle_timeouts_synced()
    assert h.dist.tp_allgather_int64.call_args_list[-1].args == ([False],)
    assert len(h.effects.failed) == 1


def test_fail_timed_out_ends_the_receive_state_of_cancelled_requests() -> None:
    """Failing a cancelled receive ends its in-progress state.

    A receive that completed after its deadline keeps its state.
    """
    h = _Harness()
    cancelled = _Request(
        1,
        is_context_only_request=False,
        state=LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS,
    )
    completed_late = _Request(
        2,
        is_context_only_request=False,
        state=LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE,
    )

    h.registry.canceled = [cancelled.py_request_id, completed_late.py_request_id]
    for request in (cancelled, completed_late):
        request.py_kv_transfer_start_time = 1.0
        h.coordinator._flag_transfer_timeout(request, "generation", 1000, current_time=2.5)
    assert h.coordinator.transfer_outcomes == (0, 0, 2)
    h.coordinator.fail_timed_out([cancelled, completed_late])

    assert cancelled.state == LlmRequestState.DISAGG_TRANS_ERROR
    assert completed_late.state == LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE
    h.active.append(completed_late)
    h.coordinator.reap_gen_receives()
    assert h.coordinator.transfer_outcomes == (0, 0, 2)
    assert h.effects.failed == [
        ("Request 1 timed out", [cancelled], False),
        ("Request 2 timed out", [completed_late], False),
    ]


def test_fail_timed_out_ends_the_receive_state_before_the_adp_buffer() -> None:
    """Under multi-rank ADP the state ends when the request is buffered, not at the synced drain."""
    h = _Harness(enable_attention_dp=True, world_size=2)
    req = _Request(
        1,
        is_context_only_request=False,
        state=LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS,
    )

    h.coordinator.fail_timed_out([req])

    assert req.state == LlmRequestState.DISAGG_TRANS_ERROR
    assert h.effects.failed == []


def test_fatal_error_during_the_synced_drain_leaves_no_stale_pending_state() -> None:
    """If the executor's error path raises (fatal), the drained requests must
    not be re-failed by the next drain."""
    h = _Harness(enable_attention_dp=True, world_size=2)
    h.dist.tp_allgather_int64.return_value = Mock(any=lambda: True)
    h.coordinator.fail_timed_out([_Request(1)])
    h.effects.fail_raises = RuntimeError("fatal")

    with pytest.raises(RuntimeError, match="fatal"):
        h.coordinator.handle_timeouts_synced()

    h.effects.fail_raises = None
    h.dist.tp_allgather_int64.return_value = Mock(any=lambda: False)
    h.coordinator.handle_timeouts_synced()
    assert len(h.effects.failed) == 1


# -- in-flight cancellation of generation receives ---------------------------


@pytest.mark.parametrize("async_receive", [True, False])
def test_receive_admission_fence_only_fails_the_unpublished_request(
    monkeypatch, async_receive
) -> None:
    monkeypatch.setattr(coordinator_module, "uses_async_gen_transfer", lambda: async_receive)
    monkeypatch.setattr(transceiver_module, "_chunk_bytes_by_kind", lambda *_: (0, 0))
    h = _Harness()
    rejected = _Request(1, is_context_only_request=False, set_kv_cache_transfer_start=Mock())
    allowed = _Request(
        2,
        is_context_only_request=False,
        set_kv_cache_transfer_start=Mock(),
        set_kv_cache_size=Mock(),
        set_kv_cache_transfer_local_size=Mock(),
    )
    h.active.extend((rejected, allowed))
    sender = Mock(_agent_failed=False, _shutdown_requested=False, _admission_lock=threading.Lock())
    receiver = object.__new__(Receiver)
    receiver.__dict__.update(
        _sessions_lock=threading.Lock(),
        _sessions={},
        _pre_cancelled_rids={},
        _shutdown=False,
        _recovery_sender=weakref.ref(sender),
        shutdown=Mock(),
    )
    node = object.__new__(KvCacheTransceiverV2)
    node.__dict__.update(
        _agent_recovery=True,
        _gen_need_sync=False,
        _gen_allgather=None,
        _gen_idle_probe=False,
        _recv_sessions={},
        _recv_reqs={},
        _send_sessions={},
        _dist=h.dist,
        _page_table=None,
        kv_transfer_timeout_ms=None,
        _create_cache_extent=Mock(return_value=SimpleNamespace(local=None)),
        _request_kv_bytes=Mock(return_value=0),
        _need_aux_transfer=Mock(return_value=False),
        _assert_disagg_history_declared=Mock(),
        _validate_bridge_req=Mock(return_value=True),
        _local_agent_ready=lambda: not sender._agent_failed,
    )
    node._init_gen_idle_poll(False)
    node._init_receive_cancellation_state()
    h.transceiver.request_and_receive_async = node.request_and_receive_async
    h.transceiver.request_and_receive_sync = node.request_and_receive_sync
    h.transceiver.check_gen_transfer_status = node.check_gen_transfer_status
    h.transceiver.has_inflight_transfer = node.has_inflight_transfer

    def open_source(req):
        fetches = SimpleNamespace(session=None)
        session = Mock(
            _enforce_physical_ownership=False,
            disagg_request_id=req.py_request_id,
            status=SessionStatus.TRANSFERRED,
            transfer_end_time=None,
            kv_cache_size_bytes=0,
        )
        session.wait_complete.return_value = WaitResult.COMPLETED
        session.kv_write_verified.return_value = True
        session.is_completed.return_value = True

        def fetch(*args, **kwargs):
            with sender._admission_lock:
                sender._agent_failed = req is rejected
            receiver.setup_session(session)
            fetches.session = session
            return Mock()

        session.close.side_effect = lambda: receiver.clear_session(req.py_request_id)
        fetches.fetch = fetch
        return fetches

    node._open_peer_source = open_source
    assert node._local_agent_ready()
    h.coordinator.receive_gen_init([rejected, allowed])

    assert rejected.state == LlmRequestState.DISAGG_TRANS_ERROR
    assert allowed.state == LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE
    assert [requests for _, requests, _ in h.effects.failed] == [[rejected]]
    assert node._recv_sessions == node._recv_reqs == receiver._sessions == {}
    assert not node._rank_info_start_failures


def _receiving(h: _Harness, rid: int, started_at: float) -> _Request:
    req = _Request(
        rid,
        is_context_only_request=False,
        is_disagg_generation_transmission_in_progress=True,
        py_kv_transfer_start_time=started_at,
    )
    h.active.append(req)
    h.transceiver.request_and_receive_async(req)
    return req


def test_timed_out_receive_is_cancelled_once_until_the_request_is_forgotten(
    inflight_cancel, clock, monkeypatch
) -> None:
    """A timed-out receive is cancelled once; later polls do not re-cancel
    while the transceiver still owns it. Once the executor frees the request
    the bookkeeping is dropped so the id can be cancelled again if reused."""
    h = _Harness(kv_transfer_timeout_ms=1000, supports_inflight_cancellation=True)
    req = _receiving(h, 1, started_at=clock["t"])
    warning = Mock()
    monkeypatch.setattr(coordinator_module.logger, "warning", warning)
    clock["t"] += 2.0

    h.coordinator.poll_gen_transfers()
    h.coordinator.poll_gen_transfers()

    assert req.py_kv_transfer_timed_out
    assert h.transceiver.call_log.count("cancel_request:1") == 1
    timeout_messages = [
        call.args[0]
        for call in warning.call_args_list
        if "deadline_owner=executor_request" in call.args[0]
    ]
    assert len(timeout_messages) == 1
    message = timeout_messages[0]
    assert message.startswith("Requesting cancellation for generation request 1")
    assert "elapsed 2000ms > kv_transfer_timeout_ms=1000ms" in message
    assert "deadline_owner=executor_request" in message

    h.coordinator.forget_request(req)
    h.transceiver.request_and_receive_async(req)
    h.coordinator.poll_gen_transfers()
    assert h.transceiver.call_log.count("cancel_request:1") == 2


def test_refused_cancellation_is_retried_on_the_next_poll(inflight_cancel, clock) -> None:
    h = _Harness(kv_transfer_timeout_ms=1000, supports_inflight_cancellation=True)
    req = _receiving(h, 1, started_at=clock["t"])
    clock["t"] += 2.0
    attempts = []
    real_cancel = h.transceiver.cancel_request

    def refuse_first(request):
        attempts.append(request.py_request_id)
        return real_cancel(request) if len(attempts) > 1 else False

    h.transceiver.cancel_request = refuse_first

    h.coordinator.poll_gen_transfers()
    h.coordinator.poll_gen_transfers()
    h.coordinator.poll_gen_transfers()

    assert attempts == [1, 1]
    assert req.py_kv_transfer_timed_out


def test_peer_rank_timeout_decision_is_mirrored_locally(inflight_cancel, clock) -> None:
    """Under TP the timeout decision is the union over ranks: a request that
    has not expired on this rank's clock is still cancelled when a peer says
    it timed out, so later error responses enter the TP collective together."""
    h = _Harness(kv_transfer_timeout_ms=1000, supports_inflight_cancellation=True, tp_size=2)
    req = _receiving(h, 1, started_at=clock["t"])  # fresh on this rank
    h.dist.tp_allreduce.return_value = 1
    h.dist.tp_allgather.return_value = [[], [1]]

    h.coordinator.poll_gen_transfers()

    assert req.py_kv_transfer_timed_out
    assert "cancel_request:1" in h.transceiver.call_log


def test_generation_error_consensus_fails_only_when_some_rank_needs_it(inflight_cancel) -> None:
    h = _Harness(supports_inflight_cancellation=True, tp_size=2)
    error_req = _Request(1, is_context_only_request=False, state=LlmRequestState.DISAGG_TRANS_ERROR)
    h.active.append(error_req)
    h.dist.tp_allgather.return_value = [[], []]  # no timed-out receives on any rank

    h.dist.tp_allreduce.return_value = 0
    h.coordinator.poll_gen_transfers()
    assert h.effects.failed == []

    assert h.coordinator.transfer_outcomes == (0, 0, 0)
    fail = h.effects.fail_requests

    def fail_after_count(*args, **kwargs):
        assert h.coordinator.transfer_outcomes == (0, 1, 0)
        h.active.remove(error_req)
        fail(*args, **kwargs)

    h.effects.fail_requests = fail_after_count
    h.dist.tp_allreduce.return_value = 1
    h.coordinator.poll_gen_transfers()
    assert h.coordinator.transfer_outcomes == (0, 1, 0)
    assert h.effects.failed == [
        ("Error in kv cache transfer for generation requests", [error_req], False)
    ]


@pytest.mark.parametrize(
    ("cause", "expected"),
    [
        ("timeout", (0, 0, 1)),
        ("error", (0, 1, 0)),
        ("native_error", (0, 1, 0)),
        ("cancel", (0, 0, 0)),
    ],
)
def test_receive_outcome_preserves_backend_failure_after_abort(cause, expected) -> None:
    h = _Harness()
    req = _receiving(h, 1, started_at=0.0)
    h.coordinator._started_gen_receives[1] = req
    h.registry.canceled = [1]
    req.kv_cache_transfer_timed_out = cause == "timeout"
    req.kv_cache_transfer_failed = cause == "native_error"
    req.state = LlmRequestState.DISAGG_TRANS_ERROR
    status = GenTransferStatus(
        [], [1] if cause == "error" else [], [req] if cause == "cancel" else []
    )
    h.transceiver.check_gen_transfer_status = Mock(return_value=status)

    h.coordinator.reap_gen_receives()
    h.coordinator.reap_gen_receives()

    assert h.coordinator.transfer_outcomes == expected


@pytest.mark.parametrize(
    ("local_status", "peer_status", "peer_timed_out", "expected"),
    [
        ("error", "completed", False, (0, 1, 0)),
        ("error", "cancelled", False, (0, 1, 0)),
        ("cancelled", "error", False, (0, 1, 0)),
        ("cancelled", "cancelled", False, (0, 0, 0)),
        ("cancelled", "error", True, (0, 0, 1)),
    ],
)
def test_pp_receive_counts_backend_evidence_during_client_abort(
    local_status, peer_status, peer_timed_out, expected
) -> None:
    h = _Harness(world_size=2, pp_size=2, supports_inflight_cancellation=True)
    req = _receiving(h, 1, started_at=0.0)
    req.state = LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS
    h.coordinator._started_gen_receives[1] = req
    h.registry.canceled = [1]
    transceiver = object.__new__(KvCacheTransceiverV2)
    transceiver._gen_need_sync = True
    transceiver._init_gen_idle_poll(False)
    transceiver._init_receive_cancellation_state()
    transceiver._gen_idle_probe = False
    transceiver._ever_had_recv_session = True
    transceiver._pending_rank_info_admissions = None
    transceiver._rank_info_start_failures = {}
    transceiver._dist = h.dist
    local_failed = local_status == "error"
    session = SimpleNamespace(
        status=SessionStatus.ERROR if local_failed else SessionStatus.CANCELLED,
        wait_complete=Mock(return_value=WaitResult.FAILED if local_failed else None),
        is_completed=lambda: False,
        has_failed=lambda: local_failed,
        close=Mock(return_value=True),
    )
    transceiver._recv_sessions = {1: session}
    transceiver._recv_reqs = {1: req}
    transceiver._poll_rank_info_admissions = lambda _: (list(transceiver._recv_sessions), [])
    peer = [
        [1] if peer_status == "cancelled" else [],
        [1] if peer_status == "error" else [],
        [1] if peer_status == "completed" else [],
        [1],
        [],
        [1] if peer_timed_out else [],
    ]
    transceiver._gen_allgather = lambda local: [local, peer if local[3] else local]
    h.transceiver.check_gen_transfer_status = transceiver.check_gen_transfer_status

    h.coordinator.reap_gen_receives()
    h.coordinator.reap_gen_receives()

    assert h.coordinator.transfer_outcomes == expected
    assert transceiver._recv_sessions == transceiver._recv_reqs == {}
    session.close.assert_called_once_with()
    if "cancelled" in (local_status, peer_status):
        assert req.state == LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS
        assert not h.effects.failed


@pytest.mark.parametrize("polled_before_completion", [False, True])
def test_native_receive_completion_preserves_observed_deadline(polled_before_completion) -> None:
    h = _Harness()
    req = _receiving(h, 1, started_at=0.0)
    h.coordinator._started_gen_receives[1] = req
    if polled_before_completion:
        h.coordinator._flag_transfer_timeout(req, "generation", 10, current_time=0.011)
    req.kv_cache_transfer_timed_out = True
    req.state = LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE
    h.coordinator.reap_gen_receives()

    assert h.coordinator.transfer_outcomes == (0, 0, 1)
    assert req.state == LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE


# -- settling cancellations and hangs ----------------------------------------
#
# The cases above stop where the coordinator asks for something (a cancel, a
# retry) or keeps waiting. These follow each scenario through to its end: the
# transceiver finally reports, the executor cleans up, and nothing is
# released, failed or cancelled a second time.

_GEN_ERROR = "Error in kv cache transfer for generation requests"
_CTX_ERROR = "Error in kv cache transfer for context requests"


def _keep_session_on_cancel(h: _Harness, *, refuse_first: int = 0) -> list:
    """Model in-flight cancellation: ``cancel_request`` is accepted after
    ``refuse_first`` refusals, but the session stays owned by the transceiver
    until a later status poll reports it. Tests script that report with
    ``cancel_recv_remotely`` / ``finish_send``. Returns the attempt log."""
    attempts = []

    def cancel(request):
        attempts.append(request.py_request_id)
        return len(attempts) > refuse_first

    h.transceiver.cancel_request = cancel
    return attempts


def _executor_cleans_up(h: _Harness, req: _Request) -> None:
    """What the executor's error path does after ``fail_requests``: the request
    leaves active_requests and the coordinator drops its bookkeeping."""
    h.active.remove(req)
    h.coordinator.forget_request(req)


def test_refused_cancellation_is_settled_once_after_the_retry_is_accepted(
    inflight_cancel, clock
) -> None:
    """A refusal leaves the receive owned and untouched; the accepted retry is
    not repeated; the request fails exactly once when the transceiver reports
    the cancelled session, and nothing happens to it after that."""
    h = _Harness(kv_transfer_timeout_ms=1000, supports_inflight_cancellation=True)
    req = _receiving(h, 1, started_at=clock["t"])
    clock["t"] += 2.0
    attempts = _keep_session_on_cancel(h, refuse_first=1)

    h.coordinator.poll_gen_transfers()  # refused
    assert attempts == [1]
    assert req.state == LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS
    assert not h.transceiver.check_gen_transfer_complete()
    assert h.effects.history == []

    h.coordinator.poll_gen_transfers()  # accepted; the session is still owned
    h.coordinator.poll_gen_transfers()  # nothing left to ask for
    assert attempts == [1, 1]
    assert not h.transceiver.check_gen_transfer_complete()
    assert h.effects.history == []

    h.transceiver.cancel_recv_remotely(req)
    h.coordinator.poll_gen_transfers()
    assert req.state == LlmRequestState.DISAGG_TRANS_ERROR
    assert h.transceiver.check_gen_transfer_complete()
    assert h.effects.failed == [(_GEN_ERROR, [req], False)]

    _executor_cleans_up(h, req)
    h.coordinator.poll_gen_transfers()
    assert attempts == [1, 1]
    assert h.effects.history == [("fail", _GEN_ERROR)]


@pytest.mark.parametrize("outcome", ["error", "complete"])
def test_timed_out_send_is_settled_once_when_the_transceiver_finally_reports(
    inflight_cancel, clock, outcome
) -> None:
    """After the in-flight cancel the send stays owned until the transceiver
    reports. A late failure releases the blocks once and fails the request
    once; a completion that beat the cancel releases once and terminates
    normally, with no error."""
    h = _Harness(kv_transfer_timeout_ms=1000, supports_inflight_cancellation=True)
    req = _Request(1)
    h.active.append(req)
    h.send(req)
    clock["t"] += 2.0
    h.coordinator.check_transfer_timeouts()
    attempts = _keep_session_on_cancel(h)
    h.coordinator.reap_context_sends(0)  # cancels once, ownership kept
    assert attempts == [1]
    assert h.in_transfer(req)
    h.kv_cache_manager.unpin_blocks_by_id.assert_not_called()

    h.transceiver.finish_send(req, outcome=outcome)
    h.coordinator.reap_context_sends(0)

    assert not h.in_transfer(req)
    h.kv_cache_manager.unpin_blocks_by_id.assert_called_once_with(1)
    assert attempts == [1]
    if outcome == "error":
        assert req.state == LlmRequestState.DISAGG_TRANS_ERROR
        assert h.effects.history == [("fail", _CTX_ERROR)]
        assert h.effects.failed == [(_CTX_ERROR, [req], False)]
        _executor_cleans_up(h, req)
    else:
        assert req.state == LlmRequestState.DISAGG_CONTEXT_COMPLETE
        assert h.effects.history == [("terminate", req)]
        assert h.active == []

    h.coordinator.reap_context_sends(0)
    assert attempts == [1]
    assert len(h.effects.history) == 1


def test_mirrored_timeout_cancels_and_fails_each_replica_once_across_ranks(
    inflight_cancel, clock
) -> None:
    """Under TP the peer's timeout is mirrored: both ranks cancel their replica
    once, keep polling in lockstep while the transceiver still owns it, fail
    it once when the cancelled session is reported, and stay quiet once the
    executor cleaned up. Both ranks enter the same collectives throughout."""
    group = FakeDistGroup(world_size=2, tp_size=2)
    ranks = [
        _Harness(
            kv_transfer_timeout_ms=1000, supports_inflight_cancellation=True, dist=group.rank(rank)
        )
        for rank in range(2)
    ]
    expired = _receiving(ranks[0], 1, started_at=clock["t"])
    fresh = _receiving(ranks[1], 1, started_at=clock["t"] + 1.5)
    attempts = [_keep_session_on_cancel(h) for h in ranks]
    clock["t"] += 2.0

    def poll(rank):
        ranks[rank].coordinator.poll_gen_transfers()

    group.run(poll)  # rank 0 expired; rank 1 mirrors the decision
    group.run(poll)  # nothing to repeat
    assert attempts == [[1], [1]]
    assert expired.py_kv_transfer_timed_out and fresh.py_kv_transfer_timed_out
    assert [h.effects.history for h in ranks] == [[], []]

    for h, req in zip(ranks, (expired, fresh)):
        h.transceiver.cancel_recv_remotely(req)
    group.run(poll)
    assert [h.effects.failed for h in ranks] == [
        [(_GEN_ERROR, [expired], False)],
        [(_GEN_ERROR, [fresh], False)],
    ]

    for h, req in zip(ranks, (expired, fresh)):
        _executor_cleans_up(h, req)
    group.run(poll)
    assert attempts == [[1], [1]]
    assert [len(h.effects.history) for h in ranks] == [1, 1]
    collectives = [[name for name, _ in h.dist.calls] for h in ranks]
    assert collectives[0] == collectives[1]
    assert collectives[0].count("tp_allgather") == 1  # the id union, once


@pytest.mark.parametrize("direction", ["context_send", "generation_receive"])
def test_a_hanging_transfer_keeps_its_resources_until_the_transceiver_settles(
    direction,
) -> None:
    """A transfer that reports nothing for many polls is left exactly as it
    is: still owned, blocks still pinned, no error, no termination. Holding on
    is the correct outcome of a hang, not releasing. Once the transceiver
    settles it, the request is released exactly once."""
    h = _Harness()
    if direction == "context_send":
        req = _Request(1)
        h.active.append(req)
        h.send(req)
        pending_state = LlmRequestState.DISAGG_CONTEXT_TRANS_IN_PROGRESS

        def poll():
            h.coordinator.reap_context_sends(0)

        def settle():
            h.transceiver.finish_send(req)
    else:
        req = _receiving(h, 1, started_at=None)
        pending_state = LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS
        poll = h.coordinator.poll_gen_transfers

        def settle():
            h.transceiver.finish_recv(req)

    for _ in range(3):
        poll()

    assert req.state == pending_state
    assert h.active == [req]
    assert h.effects.history == []
    h.kv_cache_manager.unpin_blocks_by_id.assert_not_called()
    assert "cancel_request:1" not in h.transceiver.call_log
    if direction == "context_send":
        assert h.in_transfer(req)
    else:
        assert not h.transceiver.check_gen_transfer_complete()

    settle()
    poll()

    if direction == "context_send":
        assert not h.in_transfer(req)
        h.kv_cache_manager.unpin_blocks_by_id.assert_called_once_with(1)
        assert h.effects.history == [("terminate", req)]
        assert h.active == []
    else:
        assert req.state == LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE
        assert h.transceiver.check_gen_transfer_complete()
        assert h.effects.history == []


def test_consecutive_sends_release_every_pinned_block_exactly_once() -> None:
    """Context requests hold their blocks only while a send is in flight. With
    several sends settling out of order across polls, one of them failing,
    every block is unpinned exactly once and nothing stays in transfer, so the
    capacity a context worker lent to transfers comes back in full."""
    h = _Harness()
    first, second, third, fourth = requests = [_Request(rid) for rid in (1, 2, 3, 4)]
    h.active.extend(requests)
    h.send(*requests)
    assert sorted(h.transfers.requests_in_transfer()) == [1, 2, 3, 4]

    h.transceiver.finish_send(third)
    h.coordinator.reap_context_sends(0)
    h.transceiver.finish_send(first, outcome="error")
    h.transceiver.finish_send(fourth)
    h.coordinator.reap_context_sends(0)
    _executor_cleans_up(h, first)
    h.transceiver.finish_send(second)
    h.coordinator.reap_context_sends(0)

    assert h.transfers.requests_in_transfer() == {}
    unpinned = sorted(call.args[0] for call in h.kv_cache_manager.unpin_blocks_by_id.call_args_list)
    assert unpinned == [1, 2, 3, 4]
    assert h.effects.terminated == [third, fourth, second]
    assert h.effects.failed == [(_CTX_ERROR, [first], False)]
    assert h.active == []


# -- pacing ------------------------------------------------------------------


def test_scheduler_retirement_probe_is_local_and_fresh_under_adp() -> None:
    """Fleet liveness must not hide a rank-local allocation deadlock."""
    group = FakeDistGroup(world_size=2, tp_size=2)
    ranks = [_Harness(dist=group.rank(rank), enable_attention_dp=True) for rank in range(2)]
    schedulers = []
    for h in ranks:
        manager = Mock(
            spec=KVCacheManagerV2,
            enable_joint_kv_cache_reuse=False,
            enable_block_reuse=False,
            can_share_inflight_prefix=False,
            tokens_per_block=16,
            _has_cp_helix=False,
            max_beam_width=1,
            inforward_snapshot_rows=0,
            has_cache_tier_below_gpu=False,
            kv_connector_manager=None,
        )
        manager.has_pending_preemption.return_value = False
        scheduler = KVCacheV2Scheduler(
            max_batch_size=1,
            max_num_tokens=16,
            kv_cache_manager=manager,
            scheduler_policy=CapacitySchedulerPolicy.MAX_UTILIZATION,
            enable_prefix_aware_scheduling=False,
        )
        scheduler._DEADLOCK_STALL_ITERS = 1
        scheduler.set_retiring_gen_receives_probe(
            lambda coordinator=h.coordinator: coordinator.has_local_retiring_gen_receives
        )
        schedulers.append(scheduler)

    blocked = _Request(
        10,
        state_value=LlmRequestState.CONTEXT_INIT.value,
        is_generation_in_progress_state=False,
        context_current_position=0,
    )

    def detect_stall(rank: int) -> None:
        """Run the real deadlock detector against the selected rank's ownership.

        Args:
            rank: Scheduler rank to check.
        """
        schedulers[rank]._detect_deadlock([blocked], set(), [blocked], set(), made_progress=False)

    # A newly retained local receive is visible before the next fleet vote.
    ranks[1].coordinator._retiring_gen_receives[1] = _Request(1)
    assert not any(h.coordinator.has_retiring_gen_receives for h in ranks)
    detect_stall(1)
    assert schedulers[1]._stalled_schedules == 0

    group.run(lambda rank: ranks[rank].coordinator.handle_errors_synced())
    assert all(h.coordinator.has_retiring_gen_receives for h in ranks)
    detect_stall(0)
    assert schedulers[0]._failed_requests == [blocked]
    detect_stall(1)
    assert schedulers[1]._stalled_schedules == 0

    # Local retirement is equally visible before the fleet snapshot refreshes.
    ranks[1].coordinator._retiring_gen_receives.clear()
    assert all(h.coordinator.has_retiring_gen_receives for h in ranks)
    detect_stall(1)
    assert schedulers[1]._failed_requests == [blocked]


def test_pace_idle_observes_off_list_receive_retirement(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pace retained receives even after logical requests leave the active list.

    Args:
        monkeypatch: Replaces wall-clock sleeping with an observable boundary.
    """
    sleep = Mock()
    monkeypatch.setattr(coordinator_module.time, "sleep", sleep)
    h = _Harness()
    h.coordinator._retiring_gen_receives[1] = _Request(1)
    assert h.active == []

    h.coordinator.pace_idle()
    sleep.assert_called_once_with(0.001)

    h.coordinator._retiring_gen_receives.clear()
    # A FAILED receive can still need a poll even on a vote-only rank.
    failed = _Request(2, is_context_only_request=False, state=LlmRequestState.DISAGG_TRANS_ERROR)
    h.active.append(failed)
    h.transceiver.has_inflight_transfer = Mock(return_value=True)
    sleep.reset_mock()
    h.coordinator.pace_idle()
    sleep.assert_called_once_with(0.001)
    h.transceiver.has_inflight_transfer.assert_called_once_with(failed)
    h.transceiver.has_inflight_transfer.return_value = False
    sleep.reset_mock()
    h.coordinator.pace_idle()
    sleep.assert_not_called()


@pytest.mark.parametrize(
    "ctx_inflight, request_kwargs, expect_sleep",
    [
        pytest.param(False, {}, False, id="nothing_pending"),
        pytest.param(True, {}, True, id="context_send_inflight"),
        pytest.param(False, {"is_disagg_generation_init_state": True}, True, id="gen_awaiting"),
        pytest.param(
            False,
            {"is_disagg_generation_transmission_in_progress": True},
            True,
            id="gen_receive_inflight",
        ),
    ],
)
def test_pace_idle_sleeps_only_when_a_transfer_can_unblock_the_loop(
    monkeypatch, ctx_inflight, request_kwargs, expect_sleep
) -> None:
    sleep = Mock()
    monkeypatch.setattr(coordinator_module.time, "sleep", sleep)
    h = _Harness()
    if ctx_inflight:
        h.send(_Request(1))
    h.active.append(_Request(2, is_context_only_request=False, **request_kwargs))

    h.coordinator.pace_idle()

    assert sleep.called is expect_sleep


@pytest.mark.parametrize("single_rank_adp", [False, True])
def test_native_send_keeps_idle_and_shutdown_polling_until_sampler_release(
    single_rank_adp: bool,
) -> None:
    executor = object.__new__(PyExecutor)
    executor.active_requests = []
    executor.model_engine = SimpleNamespace(model=None)
    executor.dist = SimpleNamespace(rank=0, tp_size=1, world_size=1)
    executor.waiting_queue = Mock()
    executor.kv_connector_manager = None
    executor.enable_attention_dp = single_rank_adp
    executor.is_shutdown = False
    executor.control_requests = []
    executor._disable_mpi = False
    executor.enable_iter_perf_stats = False
    executor.request_accumulated = []
    executor.canceled_req_ids = []
    executor.hang_detector = SimpleNamespace(pause=nullcontext)
    executor.request_broadcaster = RequestBroadcaster(executor.dist, executor.hang_detector)
    executor.executor_request_queue = Mock()
    executor.executor_request_queue.get_from_request_queue.return_value = []
    executor.waiting_queue.__len__ = Mock(return_value=0)
    handler = object.__new__(FinishReasonsHandler)
    handler._stop_word_allocations = {}
    handler._stop_word_history_slots = set()
    executor.sampler = SimpleNamespace(release_request=handler.release_request)
    executor.resource_manager = SimpleNamespace(free_resources=lambda req: None)
    executor._prefetched_request_ids = set()
    executor.draft_model_engine = None

    harness = _Harness()
    executor.kv_cache_transceiver = harness.transceiver
    harness.transceiver.kv_transfer_poll_interval_ms = 25
    executor._disagg_coordinator = harness.coordinator
    executor.async_transfer_manager = harness.transfers
    harness.effects.terminate_request = MethodType(PyExecutor._free_request_resources, executor)
    request = _Request(1, is_finished=True, py_seq_slot=0)
    request.py_mrope_position_delta = torch.ones((1, 1), dtype=torch.int32)
    request_ref = weakref.ref(request)
    tensor_ref = weakref.ref(request.py_mrope_position_delta)
    handler._stop_word_allocations[0] = _StopWordAllocation(request, torch.zeros(1))
    handler._stop_word_history_slots.add(0)
    harness.send(request)
    harness.kv_cache_manager.reset_mock()

    # Ordinary idle waits retain the configured poll interval. Shutdown drains actively.
    executor._fetch_and_enqueue_requests(executor.waiting_queue, total_num_live_requests=0)
    timeout = executor.executor_request_queue.get_from_request_queue.call_args.args[0]
    assert timeout.total_seconds() == 0.025
    executor.is_shutdown = True
    assert not executor.should_stop_processing
    executor._fetch_and_enqueue_requests(executor.waiting_queue, total_num_live_requests=0)
    timeout = executor.executor_request_queue.get_from_request_queue.call_args.args[0]
    assert timeout.total_seconds() == 0
    assert not executor.executor_request_queue.get_from_request_queue.call_args.kwargs[
        "wait_for_batch"
    ]
    executor.disagg.poll_progress_when_idle()
    assert harness.in_transfer(request)
    assert 0 in handler._stop_word_allocations

    harness.transceiver.finish_send(request)
    executor.disagg.poll_progress_when_idle()
    assert request.state == LlmRequestState.DISAGG_CONTEXT_COMPLETE
    assert not harness.in_transfer(request)
    assert handler._stop_word_allocations == {}
    assert handler._stop_word_history_slots == set()
    del request
    assert request_ref() is None
    assert tensor_ref() is None
    assert executor.should_stop_processing
    executor.is_shutdown = False
    executor._fetch_and_enqueue_requests(executor.waiting_queue, total_num_live_requests=0)
    executor.executor_request_queue.get_from_request_queue.assert_called_with(
        None, wait_for_batch=True
    )


@pytest.mark.parametrize("paces", [False, True], ids=["fixed_sleep", "paces_on_progress"])
def test_the_fetch_registers_the_waiting_queues_next_reordering(monkeypatch, paces) -> None:
    """The production fetch, once its new requests are in, registers the waiting queue's next
    reordering as a deadline of the pacing's wait, where the pacing may wait, counted from this
    rank's time of the queue's clock observation (the broadcaster's ``rank0_local``); with the
    fixed sleep there is nothing to register. Fail-before: a registration under a branch that
    never ran passed the source check alone, and the delay counted from the registration."""
    from tensorrt_llm._torch.pyexecutor import py_executor

    registered = []
    monkeypatch.setattr(
        py_executor,
        "_wake_on_clock_due",
        lambda executor, delay, observed_at=None: registered.append((delay, observed_at)),
    )
    executor = object.__new__(PyExecutor)
    executor.active_requests = []
    executor.dist = SimpleNamespace(rank=0, tp_size=1, world_size=1)
    executor.waiting_queue = Mock()
    executor.waiting_queue.__len__ = Mock(return_value=0)
    executor.waiting_queue.seconds_until_reorder.return_value = 4.0
    executor.kv_connector_manager = None
    executor.enable_attention_dp = False
    executor.is_shutdown = False
    executor.control_requests = []
    executor._disable_mpi = False
    executor.enable_iter_perf_stats = False
    executor.request_accumulated = []
    executor.canceled_req_ids = []
    executor.hang_detector = SimpleNamespace(pause=nullcontext)
    executor.request_broadcaster = RequestBroadcaster(
        executor.dist, executor.hang_detector, sync_clock=True
    )
    executor._waiting_queue_needs_clock = True
    executor.executor_request_queue = Mock()
    executor.executor_request_queue.get_from_request_queue.return_value = []
    executor._paces_on_transfer_progress = paces
    harness = _Harness()
    executor.kv_cache_transceiver = harness.transceiver
    harness.transceiver.kv_transfer_poll_interval_ms = 25
    executor._disagg_coordinator = harness.coordinator
    executor.async_transfer_manager = harness.transfers

    executor._fetch_and_enqueue_requests(executor.waiting_queue, total_num_live_requests=0)

    executor.waiting_queue.add_requests.assert_called_once_with([])
    broadcaster = executor.request_broadcaster
    executor.waiting_queue.set_now.assert_called_once_with(broadcaster.rank0_now)
    assert broadcaster.rank0_local is not None
    assert registered == ([(4.0, broadcaster.rank0_local)] if paces else [])


@pytest.mark.parametrize("paces", [False, True], ids=["fixed_sleep", "paces_on_progress"])
def test_the_preemption_step_registers_its_next_forced_resume(monkeypatch, paces) -> None:
    """The production fetch's GEN preemption step registers its next forced resume as a deadline
    of the executor's own pacing waits, where the pacing may wait: rank 0's clock observation
    plus the resume's delay and the wake margin, under the executor's token. With the fixed sleep
    there is nothing to register. Fail-before: only a source check covered this registration, so
    one that an earlier return skipped passed."""
    from tensorrt_llm._torch.pyexecutor import py_executor

    class Popped(Exception):
        """The fetch went on past its preemption step."""

    def pop(*args):
        raise Popped

    deadlines = []
    monkeypatch.setattr(
        py_executor,
        "TRANSFER_PROGRESS",
        SimpleNamespace(wake_by=lambda due, owner, slot: deadlines.append((due, owner, slot))),
    )
    executor = object.__new__(PyExecutor)
    executor.enable_attention_dp = False
    executor.dist = SimpleNamespace(rank=0, tp_size=1, world_size=1)
    executor._kv_load_tracker = SimpleNamespace(begin_step=lambda *args: None)
    executor._kv_cache_capacity = None
    executor.adp_router = SimpleNamespace(exclude_retiring_requests=False)
    executor.kv_cache_transceiver = None
    executor._fetch_and_enqueue_requests = lambda *args, **kwargs: None
    executor._cancel_queued_requests = lambda waiting_queue: None
    executor._get_request_admission_capacity = lambda: 8
    executor.scheduler = SimpleNamespace(set_gen_paused_ids=lambda paused, resumed: None)
    executor.request_broadcaster = SimpleNamespace(rank0_now=50.0, rank0_local=100.0)
    executor._gen_preemption = SimpleNamespace(
        step=lambda active, now, capacity, total, waiting_queue: total,
        paused_ids=set(),
        resumed_ids=set(),
        seconds_until_resume=lambda: 2.0,
        maybe_log=lambda: None,
    )
    executor._paces_on_transfer_progress = paces
    executor._pace_group_eligible = False
    executor._pacing_owner = owner = object()
    executor._pop_from_waiting_queue = pop

    with pytest.raises(Popped):
        executor._fetch_new_requests(Mock(), [])

    margin = py_executor._CLOCK_WAKE_MARGIN_S
    assert deadlines == ([(pytest.approx(102.0 + margin), owner, "clock")] if paces else [])


@pytest.mark.parametrize("queued", [False, True], ids=["queue_empty", "request_queued"])
def test_pace_idle_does_not_delay_a_queued_request(monkeypatch, queued) -> None:
    """A request already in the request queue is work the next iteration
    fetches, so a pending transfer does not hold it back with a sleep."""
    sleep = Mock()
    monkeypatch.setattr(coordinator_module.time, "sleep", sleep)
    h = _Harness()
    h.send(_Request(1))
    h.registry.queued = queued

    h.coordinator.pace_idle()

    assert sleep.called is not queued


def test_pace_idle_keeps_the_sleep_on_more_ranks(monkeypatch) -> None:
    """On two ranks the next pass starts with a collective that waits for the
    other rank's sleep, so a queued request does not skip this rank's."""
    sleep = Mock()
    monkeypatch.setattr(coordinator_module.time, "sleep", sleep)
    h = _Harness(world_size=2)
    h.send(_Request(1))
    h.registry.queued = True

    h.coordinator.pace_idle()

    sleep.assert_called_once_with(0.001)


@pytest.mark.parametrize(
    "rings, world_size, kv_connector, env, paces",
    [
        pytest.param(True, 1, False, {}, True, id="python_transceiver"),
        pytest.param(False, 1, False, {}, False, id="cpp_transceiver"),
        pytest.param(True, 2, False, {}, False, id="two_ranks"),
        pytest.param(True, 1, True, {}, False, id="kv_connector"),
        pytest.param(
            True, 1, False, {"TRTLLM_DISABLE_KV_CACHE_TRANSFER_OVERLAP": "1"}, False, id="sync"
        ),
        pytest.param(
            True,
            1,
            False,
            {"TRTLLM_DISAGG_BENCHMARK_GEN_ONLY": "1"},
            False,
            id="gen_only_benchmark",
        ),
    ],
)
def test_pacing_waits_for_progress_only_where_every_change_rings(
    monkeypatch, rings, world_size, kv_connector, env, paces
) -> None:
    """pace_idle waits for TRANSFER_PROGRESS only with a transceiver whose
    threads ring it, one rank, asynchronous receives (not the synchronous
    transfer, nor the generation-only benchmark, which has no context side)
    and no KV connector; anything else keeps the 1 ms sleep. The group form,
    on two ranks, follows the same switches."""
    for name in ("TRTLLM_DISABLE_KV_CACHE_TRANSFER_OVERLAP", "TRTLLM_DISAGG_BENCHMARK_GEN_ONLY"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    transceiver = SimpleNamespace(rings_transfer_progress=rings)
    dist = SimpleNamespace(world_size=world_size)

    paced = coordinator_module.paces_on_transfer_progress(transceiver, dist, kv_connector)

    assert paced is (paces and coordinator_module.TransferProgress.supported())
    if world_size == 1:
        grouped = coordinator_module.paces_on_transfer_progress(
            transceiver, SimpleNamespace(world_size=2), kv_connector, group=True
        )
        assert grouped is (paces and coordinator_module.TransferProgress.supported())


def _paced_harness(monkeypatch, rings=0, **kwargs):
    """A coordinator that paces on progress, its waits and sleeps recorded.

    The doorbell's count reads ``rings``; each recorded wait gets its timeout.
    """
    waits, sleeps = [], []
    monkeypatch.setattr(coordinator_module.time, "sleep", sleeps.append)
    progress = coordinator_module.TRANSFER_PROGRESS
    monkeypatch.setattr(progress, "wait", lambda since, timeout, owner: waits.append(timeout))
    monkeypatch.setattr(progress, "rings", lambda: rings)
    h = _Harness(**kwargs)
    h.coordinator._paces_on_progress = True
    return h, waits, sleeps


def test_paced_wait_ends_just_after_the_first_transfer_deadline(monkeypatch) -> None:
    """A send's and a receive's timeouts run from their starts; the wait ends at
    a ring or just after the first, since the timeout check is strict."""
    h, waits, sleeps = _paced_harness(monkeypatch, kv_transfer_timeout_ms=1000)
    monkeypatch.setattr(coordinator_module.time, "monotonic", lambda: 100.0)
    h.send(_Request(1))
    h.transfers.requests_in_transfer()[1].py_kv_transfer_start_time = 99.75
    h.active.append(
        _Request(
            2,
            is_context_only_request=False,
            is_disagg_generation_transmission_in_progress=True,
            py_kv_transfer_start_time=99.5,
        )
    )

    h.coordinator.pace_idle()

    assert sleeps == []
    assert waits == [pytest.approx(0.5 + coordinator_module._DEADLINE_SLACK_S)]


def test_paced_wait_without_a_transfer_timeout_waits_for_a_ring(monkeypatch) -> None:
    h, waits, sleeps = _paced_harness(monkeypatch, kv_transfer_timeout_ms=None)
    h.send(_Request(1))

    h.coordinator.pace_idle()

    assert sleeps == [] and waits == [None]


@pytest.mark.parametrize("on_progress", [False, True], ids=["fixed_sleep", "progress_park"])
@pytest.mark.parametrize("reaped", [False, True], ids=["nothing_reaped", "one_send_reaped"])
def test_a_send_reaped_after_the_scheduler_runs_the_next_pass_at_once(
    monkeypatch, on_progress, reaped
) -> None:
    """Sends 1 and 2 hold KV, and context request 3 waits for capacity. The
    scheduler runs before the idle reap (poll_progress_when_idle), so it could
    not fit request 3 while send 1's KV was pinned. Once that reap releases
    send 1, the next pass may fit request 3, so this pass does not pace, though
    send 2 is still pending. The pass after it, with nothing released, paces
    again; a pass that released nothing paces as before."""
    h, waits, sleeps = _paced_harness(monkeypatch, kv_transfer_timeout_ms=None)
    h.coordinator._paces_on_progress = on_progress
    paced = ([None], []) if on_progress else ([], [0.001])
    first, second = _Request(1), _Request(2)
    h.active.extend([first, second, _Request(3)])
    h.send(first, second)

    h.coordinator.handle_errors_synced()
    if reaped:
        h.transceiver.finish_send(first)
    h.coordinator.poll_progress_when_idle(batch_is_empty=True)
    h.coordinator.pace_idle()

    assert h.in_transfer(first) is not reaped and h.in_transfer(second)
    assert (waits, sleeps) == (([], []) if reaped else paced)
    if reaped:
        h.coordinator.handle_errors_synced()
        h.coordinator.poll_progress_when_idle(batch_is_empty=True)
        h.coordinator.pace_idle()
        assert (waits, sleeps) == paced


@pytest.mark.parametrize("on_progress", [False, True], ids=["fixed_sleep", "progress_park"])
@pytest.mark.parametrize("freed", [False, True], ids=["nothing_freed", "one_request_freed"])
def test_a_request_freed_after_the_scheduler_runs_the_next_pass_at_once(
    monkeypatch, on_progress, freed
) -> None:
    """Request 1's last token was in flight, so it still held its KV when the scheduler ran,
    and gen-init request 2 did not fit; its receive starts only once it is scheduled, and nothing
    rings for that. The same pass then terminates request 1, whose free goes through
    forget_request, so this pass does not pace: the next one may fit request 2. The pass after it,
    with nothing freed, paces again; a pass that freed nothing paces as before. Fail-before: the
    pass parked, on one rank until some unrelated ring, with request 2 waiting."""
    h, waits, sleeps = _paced_harness(monkeypatch, kv_transfer_timeout_ms=None)
    h.coordinator._paces_on_progress = on_progress
    paced = ([None], []) if on_progress else ([], [0.001])
    finished = _Request(1, is_context_only_request=False)
    waiter = _Request(2, is_context_only_request=False, is_disagg_generation_init_state=True)
    h.active.extend([finished, waiter])

    h.coordinator.handle_errors_synced()
    if freed:
        h.active.remove(finished)
        h.coordinator.forget_request(finished)
    h.coordinator.pace_idle()

    assert (waits, sleeps) == (([], []) if freed else paced)
    if freed:
        h.coordinator.handle_errors_synced()
        h.coordinator.pace_idle()
        assert (waits, sleeps) == paced


@pytest.mark.parametrize("freed", [False, True], ids=["nothing_freed", "one_request_freed"])
def test_a_request_freed_in_the_pass_ends_the_groups_pace_at_once(monkeypatch, freed) -> None:
    """In a pace group, a rank that freed a request's KV in this pass ends the group's pace at
    once, as a single rank's does not start: the KV may fit a request its scheduler could not.
    Fail-before: the group parked."""
    monkeypatch.setattr(
        type(coordinator_module.TRANSFER_PROGRESS), "started", property(lambda _: True)
    )
    h = _Harness(world_size=2)
    group = SimpleNamespace(leader=False, pace=Mock(), link_failed=False)
    h.coordinator.set_pace_group(group)
    finished = _Request(1, is_context_only_request=False)
    h.active.extend(
        [finished, _Request(2, is_context_only_request=False, is_disagg_generation_init_state=True)]
    )
    h.coordinator._pace_verdict = True  # this pass's vote lets the group park

    if freed:
        h.active.remove(finished)
        h.coordinator.forget_request(finished)
    h.coordinator.pace_idle()

    assert group.pace.call_args.args[2] == (0.0 if freed else None)


@pytest.mark.parametrize("peer", ["waiting", "ready"])
def test_paced_wait_follows_a_sends_peer(monkeypatch, peer) -> None:
    """A send still waiting for its peer is exempt until the peer-wait cap; once
    the peer has asked, its timeout runs from that moment."""
    h, waits, _ = _paced_harness(monkeypatch, kv_transfer_timeout_ms=1000)
    monkeypatch.setattr(coordinator_module.time, "monotonic", lambda: 100.0)
    if peer == "waiting":
        h.transceiver.context_transfer_is_waiting_for_peer = lambda req: True
        expected = coordinator_module._CTX_PEER_WAIT_TIMEOUT_MULTIPLIER - 1.0
    else:
        h.transceiver.context_transfer_peer_ready_time = lambda req: 99.9
        expected = 0.9
    h.send(_Request(1))
    h.transfers.requests_in_transfer()[1].py_kv_transfer_start_time = 99.0

    h.coordinator.pace_idle()

    assert waits == [pytest.approx(expected + coordinator_module._DEADLINE_SLACK_S)]


@pytest.mark.parametrize(
    "pending",
    [
        "legacy_retry",
        "timed_out_send",
        "deferred_receive",
        "cancellation_handoff",
        "peer_failed_cancellation",
        "agent_recovery",
    ],
)
def test_work_only_polling_advances_keeps_the_1ms_sleep(monkeypatch, pending) -> None:
    h, waits, sleeps = _paced_harness(monkeypatch, kv_transfer_timeout_ms=1000)
    h.send(_Request(1))
    if pending == "legacy_retry":
        h.coordinator._legacy_retire_retry[7] = 3
    elif pending == "timed_out_send":
        h.transfers.requests_in_transfer()[1].py_kv_transfer_timed_out = True
    elif pending == "deferred_receive":
        h.coordinator._deferred_gen_receives.append(_Request(3))
    elif pending == "cancellation_handoff":
        # Each poll retries the handoff until the fence and the transceiver take it.
        h.coordinator._pending_gen_cancellation_intents[3] = False
    elif pending == "peer_failed_cancellation":
        # The error path retries the cancellation each poll after a peer's failure.
        h.coordinator._peer_failed_gen_cancellations.add(3)
    else:
        # A rebuilt NIXL agent rings nothing: admission reopens at a poll.
        h.transceiver.has_pending_agent_recovery = True

    h.coordinator.pace_idle()

    assert sleeps == [0.001] and waits == []


@pytest.mark.parametrize(
    "average_gap, quiet_paces, parks",
    [(0.010, 1, True), (0.002, 5, False), (0.002, 12, True), (0.010, 0, False)],
    ids=["rare_rings", "frequent_rings", "quiet_again", "after_a_ring"],
)
def test_pacing_parks_only_where_a_park_costs_less_than_the_sleep(
    monkeypatch, average_gap, quiet_paces, parks
) -> None:
    """A wake by a ring costs several fixed-pacing wakes, so the loop parks only
    while rings are rare (or have stopped), and never right after a pace that
    saw one: it wakes no more often than the fixed pacing, and rings during a
    sleep coalesce. Otherwise it keeps the 1 ms sleep."""
    h, waits, sleeps = _paced_harness(monkeypatch, kv_transfer_timeout_ms=None)
    h.send(_Request(1))
    c = h.coordinator
    c._progress_gap = average_gap
    c._progress_quiet_paces = quiet_paces

    c.pace_idle()

    assert (waits, sleeps) == (([None], []) if parks else ([], [0.001]))


@pytest.mark.parametrize(
    "quiet_paces, rings, gap_after, quiet_after",
    [
        (4, 2, 0.004 + (0.0025 - 0.004) / 8, 0),
        (100, 1, 0.004 + (coordinator_module._GAP_CAP_S - 0.004) / 8, 0),
        (1, 1, 0.004 * 0.875, 0),
        (0, 1, 0.004 * 0.875, 0),
        (3, 0, 0.004, 4),
    ],
    ids=["after_a_quiet_spell", "capped", "short_spell", "back_to_back", "no_ring"],
)
def test_the_average_gap_follows_the_rings_a_pace_sees(
    monkeypatch, quiet_paces, rings, gap_after, quiet_after
) -> None:
    """A pace's rings fold into an average over about eight rings: the time
    since the last pace with rings, per ring and capped, or zero when that time
    is under half the park gap. A pace with none extends the quiet spell. A
    busy pace after a busy one leaves its decay pending until the next quiet
    pace, so the average checked is the one the gate reads then."""
    h, _, _ = _paced_harness(monkeypatch, kv_transfer_timeout_ms=None)
    count = {"rings": 0}
    monkeypatch.setattr(coordinator_module.TRANSFER_PROGRESS, "rings", lambda: count["rings"])
    monkeypatch.setattr(coordinator_module.time, "sleep", lambda seconds: count.update(rings=rings))
    monkeypatch.setattr(
        coordinator_module.TRANSFER_PROGRESS,
        "wait",
        lambda since, timeout, owner: count.update(rings=rings),
    )
    clock = iter([100.0, 100.001])
    monkeypatch.setattr(coordinator_module.time, "monotonic", lambda: next(clock, 100.001))
    h.send(_Request(1))
    c = h.coordinator
    c._progress_gap, c._progress_quiet_paces = 0.004, quiet_paces

    c.pace_idle()

    assert c._progress_gap * 0.875**c._progress_decays == pytest.approx(gap_after)
    assert c._progress_decays == (1 if quiet_paces == 0 and rings else 0)
    assert c._progress_quiet_paces == quiet_after
    assert c._progress_counted == rings and c._progress_seen == rings


def test_a_ring_since_the_snapshot_keeps_the_sleep(monkeypatch) -> None:
    """The iteration's head snapshots the ring count; a ring after it means this
    pass's polls may not have seen that progress, so the loop does not park:
    it sleeps, as the fixed pacing does, and polls again."""
    h, waits, sleeps = _paced_harness(monkeypatch, rings=5, kv_transfer_timeout_ms=None)
    h.send(_Request(1))
    h.coordinator.handle_errors_synced()
    assert h.coordinator._progress_seen == 5
    monkeypatch.setattr(coordinator_module.TRANSFER_PROGRESS, "rings", lambda: 6)

    h.coordinator.pace_idle()

    assert sleeps == [0.001] and waits == []


def test_paced_wait_pauses_hang_detection(monkeypatch) -> None:
    """A wait for progress may outlast the hang timeout, as a blocking request
    fetch may, so it runs with hang detection paused."""
    h, _, _ = _paced_harness(monkeypatch, kv_transfer_timeout_ms=None)
    events = []

    class _Pause:
        def __enter__(self):
            events.append("pause")

        def __exit__(self, *exc):
            events.append("resume")

    h.coordinator._pause_hang_detector = _Pause
    monkeypatch.setattr(
        coordinator_module.TRANSFER_PROGRESS,
        "wait",
        lambda since, timeout, owner: events.append("wait"),
    )
    h.send(_Request(1))

    h.coordinator.pace_idle()

    assert events == ["pause", "wait", "resume"]


def test_a_paced_receive_rings_when_its_admission_fence_completes(monkeypatch) -> None:
    """A receive published only after its admission fence has the fence ring
    the doorbell, so the poll that publishes it follows the fence. The fence
    rings on the coordinator's executor's own helper (its pacing token)."""
    for name in ("TRTLLM_DISABLE_KV_CACHE_TRANSFER_OVERLAP", "TRTLLM_DISAGG_BENCHMARK_GEN_ONLY"):
        monkeypatch.delenv(name, raising=False)
    rung_after = []
    monkeypatch.setattr(
        coordinator_module.TRANSFER_PROGRESS,
        "ring_after",
        lambda fence, owner: rung_after.append((fence, owner)),
    )
    h = _Harness(defer_unready_gen_receives=True)
    h.coordinator._paces_on_progress = True
    owner = h.coordinator._pacing_owner = object()
    fence = Mock()
    fence.query.return_value = False
    h.kv_cache_manager.take_disagg_receive_ready = Mock(return_value=fence)
    request = _Request(
        7, is_context_only_request=False, state=LlmRequestState.DISAGG_GENERATION_INIT
    )

    h.coordinator.receive_gen_init([request])

    assert rung_after == [(fence, owner)]


def test_a_receive_whose_fence_cannot_ring_is_polled_until_it_is_published(monkeypatch) -> None:
    """A receive published only after its admission fence asks the doorbell to ring once the fence
    completes. Where that cannot start (no thread left for the fence helper), the admission stands
    all the same: the receive is work that only polling advances, so the pace keeps the fixed 1 ms
    sleep until a poll finds its fence done and publishes it, and the pace after that parks again.
    The failure is logged once. Fail-before: receive_gen_init raised, which ended the executor
    loop."""
    for name in ("TRTLLM_DISABLE_KV_CACHE_TRANSFER_OVERLAP", "TRTLLM_DISAGG_BENCHMARK_GEN_ONLY"):
        monkeypatch.delenv(name, raising=False)

    def cannot_start(fence, owner):
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(coordinator_module.TRANSFER_PROGRESS, "ring_after", cannot_start)
    logger = Mock()
    monkeypatch.setattr(coordinator_module, "logger", logger)
    h, waits, sleeps = _paced_harness(
        monkeypatch, kv_transfer_timeout_ms=None, defer_unready_gen_receives=True
    )
    fences = {7: Mock(), 8: Mock()}
    for fence in fences.values():
        fence.query.return_value = False
    h.kv_cache_manager.take_disagg_receive_ready = Mock(
        side_effect=lambda req: fences[req.py_request_id]
    )
    requests = [
        _Request(rid, is_context_only_request=False, state=LlmRequestState.DISAGG_GENERATION_INIT)
        for rid in fences
    ]
    h.active.extend(requests)

    h.coordinator.receive_gen_init(requests)
    for request in requests:
        request.is_disagg_generation_transmission_in_progress = True  # as its state now reads
    h.coordinator.pace_idle()

    assert (waits, sleeps) == ([], [0.001])
    assert logger.warning.call_count == 1
    for rid, fence in fences.items():
        fence.query.return_value = True
        h.coordinator.poll_gen_transfers()
        assert f"request_and_receive_async:{rid}" in h.transceiver.call_log
        h.coordinator.pace_idle()
    # Request 8 still waited for its poll after request 7's; then the pace parked.
    assert (waits, sleeps) == ([None], [0.001, 0.001])
