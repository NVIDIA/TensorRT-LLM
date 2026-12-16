# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Observational KV profiling contracts; transport is controlled by CPU doubles."""

import gc
import weakref
from collections.abc import Iterator, ValuesView
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from threading import Event, Lock, current_thread
from types import SimpleNamespace
from unittest.mock import Mock, PropertyMock

import pytest
import torch
from fake_kv_cache_transceiver import FakeKvCacheTransceiver
from profiler_test_utils import decode_profiler_metadata, select_regions

from tensorrt_llm import _profiler
from tensorrt_llm._torch.disaggregation import kv_cache_transceiver as factory
from tensorrt_llm._torch.disaggregation.base.transfer import SessionStatus, WaitResult
from tensorrt_llm._torch.disaggregation.kv_cache_transceiver import (
    BindKvCacheTransceiver,
    CtxTransferStatus,
    GenTransferStatus,
    KvCacheTransceiver,
)
from tensorrt_llm._torch.disaggregation.native.retirement import RetirementWatchdog
from tensorrt_llm._torch.disaggregation.native.transfer import (
    KVSendTask,
    MessageType,
    Sender,
    TaskStatus,
    TxSession,
)
from tensorrt_llm._torch.disaggregation.orchestration.cancellation import (
    ReceiveCancellation,
    ReceiveCancellationVote,
)
from tensorrt_llm._torch.disaggregation.profiler import _ProfiledKvCacheTransceiver
from tensorrt_llm._torch.disaggregation.transceiver import KvCacheTransceiverV2
from tensorrt_llm.bindings import LlmRequestState
from tensorrt_llm.disaggregated_params import DisaggregatedParams, DisaggScheduleStyle
from tensorrt_llm.llmapi.llm_args import CacheTransceiverConfig

pytestmark = pytest.mark.cpu_only


class _Request(SimpleNamespace):
    """Weak-referenceable request stand-in, like the Python LlmRequest subclass."""


def _request(
    rid: int = 5, transfer_id: int | None = 17, ctx_id: int | None = None
) -> SimpleNamespace:
    """Build a request with independent public, peer, and native status
    aliases.
    """
    return _Request(
        request_id=rid,
        py_request_id=transfer_id if transfer_id is not None else rid,
        py_disaggregated_params=SimpleNamespace(
            disagg_request_id=transfer_id, ctx_request_id=ctx_id
        ),
        prompt_len=128,
        state=None,
        py_kv_send_session_retired=False,
        py_kv_receive_cancel_disposition=None,
    )


def _v2_owner() -> KvCacheTransceiverV2:
    """Skip transport construction while preserving outcome-observation state."""
    owner = object.__new__(KvCacheTransceiverV2)
    owner._init_receive_cancellation_state()
    owner._enable_pipelined_transfer = False
    owner._profile_send_outcomes = {}
    owner._profile_send_observers = set()
    owner._profile_send_failures = set()
    return owner


def _wrap(
    backend: KvCacheTransceiver, monkeypatch: pytest.MonkeyPatch
) -> _ProfiledKvCacheTransceiver:
    select_regions(monkeypatch, "kv")
    wrap = getattr(factory, "_maybe_profile_kv_cache_transceiver", None)
    assert callable(wrap), "KV factory lacks opt-in observational wrapping"
    wrapper = wrap(backend, "NIXL", SimpleNamespace(rank=3))
    assert isinstance(wrapper, _ProfiledKvCacheTransceiver)
    return wrapper


@pytest.fixture
def events(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    captured: list[tuple[str, str]] = []

    @contextmanager
    def record(name: str, args: str = "") -> Iterator[None]:
        captured.append((name, args))
        yield

    monkeypatch.setattr(torch.autograd, "_profiler_enabled", lambda: True)
    monkeypatch.setattr(torch.profiler, "record_function", record)
    return captured


class _ScriptedTransceiver(FakeKvCacheTransceiver):
    """Adds contract branches that the shared strict fake deliberately excludes."""

    def __init__(self) -> None:
        super().__init__(123, supports_inflight_cancellation=True, consumes_transfer_buffer=False)
        self.cancels = iter([False, False, True])
        self.owned: bool | None = False
        self.submit_error: Exception | None = None
        self.shutdown_error: Exception | None = None
        self.send_terminal: str | None = None
        self.observed: set[int] = set()
        self.observed_status_ids: dict[int, int] = {}
        self.polls: list[tuple[str, int | None, bool]] = []

    @property
    def pipeline_transfer_enabled(self) -> bool:
        return True

    @property
    def receive_completion_uses_request_state(self) -> bool:
        return True

    def has_inflight_transfer(self, req: SimpleNamespace) -> bool:
        return bool(self.owned)

    def transfer_resource_ownership(self, req: SimpleNamespace) -> bool | None:
        return self.owned

    def has_retired_send_session(self, req: SimpleNamespace) -> bool:
        return True

    def has_poisoned_transfer_buffer(self) -> bool:
        return True

    def start_send_terminal_outcome_observation(self, req: SimpleNamespace) -> None:
        """Track requests whose scripted send outcomes may be observed."""
        self.observed.add(id(req))
        self.observed_status_ids[id(req)] = self.status_request_id(req)

    def stop_send_terminal_outcome_observation(self, req: SimpleNamespace) -> None:
        self.observed.discard(id(req))
        self.observed_status_ids.pop(id(req), None)

    def get_send_terminal_outcome(self, req: SimpleNamespace) -> str | None:
        return self.send_terminal

    def get_send_terminal_outcomes(self) -> dict[int, str]:
        """Return scripted outcomes only for sends with active observation
        claims.
        """
        if self.send_terminal is None:
            return {}
        return {rid: self.send_terminal for rid in self.observed_status_ids.values()}

    def respond_and_send_async(self, req: SimpleNamespace) -> None:
        """Record send submission, preserving a scripted admission failure."""
        self.call_log.append("send")
        if self.submit_error is not None:
            raise self.submit_error
        req.state = LlmRequestState.DISAGG_CONTEXT_TRANS_IN_PROGRESS

    def check_context_transfer_status(
        self, at_least_request_num: int | None, mark_complete: bool = False
    ) -> CtxTransferStatus:
        self.polls.append(("context", at_least_request_num, mark_complete))
        return CtxTransferStatus([], [])

    def cancel_request(self, req: SimpleNamespace) -> bool:
        return next(self.cancels)

    def get_data_transceiver_state(self) -> bytes:
        return b"native-state"

    def get_status_dump(self) -> str:
        return "native-status"

    def shutdown(self) -> None:
        """Record shutdown and propagate its scripted failure for retry
        tests.
        """
        self.call_log.append("shutdown")
        if self.shutdown_error is not None:
            raise self.shutdown_error


class _NativeSendBoundary:
    """Model the native sender's duplicate guard and destructive status channel."""

    def __init__(self) -> None:
        self.pending: set[int] = set()
        self.completed: list[int] = []
        self.failed: list[int] = []

    def respond_and_send_async(self, req: SimpleNamespace) -> None:
        if req.request_id in self.pending:
            raise RuntimeError("Request already queued for KV cache transfer")
        self.pending.add(req.request_id)

    def check_context_transfer_status(
        self, at_least_request_num: int | None, mark_complete: bool = False
    ) -> tuple[list[int], list[int]]:
        completed, failed = self.completed, self.failed
        self.completed, self.failed = [], []
        return completed, failed


@pytest.mark.parametrize("regions", [frozenset(), frozenset({"workflow", "mpi"})])
def test_disabled_wrapper_preserves_identity(
    monkeypatch: pytest.MonkeyPatch, regions: frozenset[str]
) -> None:
    backend = FakeKvCacheTransceiver()
    select_regions(monkeypatch, *regions)
    wrap = getattr(factory, "_maybe_profile_kv_cache_transceiver", None)
    assert callable(wrap), "KV factory lacks disabled identity contract"
    assert wrap(backend, "NIXL", None) is backend


def test_context_completion_is_correlated_once_and_metadata_cached(
    monkeypatch: pytest.MonkeyPatch, events: list
) -> None:
    """Verify one send completion reuses its submission metadata and aliases."""
    backend = FakeKvCacheTransceiver()
    wrapper = _wrap(backend, monkeypatch)
    req = _request()
    wrapper.respond_and_send_async(req)
    req.prompt_len = 256
    backend.finish_send(req)
    status = wrapper.check_context_transfer_status(0)
    wrapper.check_context_transfer_status(0)
    assert status == CtxTransferStatus([17], [])
    assert [name for name, _ in events] == [
        "trtllm::kv_transfer_submit",
        "trtllm::kv_transfer_complete",
    ]
    assert events[0][1] == events[1][1]
    region, fields = decode_profiler_metadata(events[0][1])
    assert region == "kv"
    assert fields["kv.request_id"] == 5 and fields["kv.transfer_id"] == 17
    assert fields["kv.prompt_tokens"] == 128
    assert (fields["kv.role"], fields["kv.direction"], fields["kv.backend"], fields["kv.rank"]) == (
        "context",
        "send",
        "NIXL",
        3,
    )
    assert not wrapper._records


@pytest.mark.parametrize(
    "outcome,event", [("complete", "complete"), ("error", "failed"), ("cancel", "cancelled")]
)
def test_python_receive_named_outcomes(
    monkeypatch: pytest.MonkeyPatch, events: list, outcome: str, event: str
) -> None:
    """Verify native completion IDs produce the matching receive terminal
    marker.
    """
    backend = FakeKvCacheTransceiver()
    wrapper = _wrap(backend, monkeypatch)
    req = _request()
    wrapper.request_and_receive_async(req)
    backend.finish_recv(req, outcome)
    result = wrapper.check_gen_transfer_status(0)
    wrapper.check_gen_transfer_status(0)
    if outcome == "cancel":
        assert result.cancelled_requests == [req]
        assert req.state == LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS
    assert events[-1][0] == f"trtllm::kv_transfer_{event}"
    assert len(events) == 2
    assert not wrapper._records


def test_executor_receive_timeout_traces_failure_only_after_successful_retry(
    monkeypatch: pytest.MonkeyPatch, events: list
) -> None:
    """The coordinator knows the receive timed out before cancellation sets the error state."""
    from coordinator_harness import CoordinatorHarness, TransferRequest

    monkeypatch.delenv("TRTLLM_DISABLE_KV_CACHE_TRANSFER_OVERLAP", raising=False)
    monkeypatch.delenv("TRTLLM_DISAGG_BENCHMARK_GEN_ONLY", raising=False)
    harness = CoordinatorHarness(kv_transfer_timeout_ms=1000)
    wrapper = _wrap(harness.transceiver, monkeypatch)
    harness.coordinator._transceiver = wrapper
    req = TransferRequest(
        1,
        prompt_len=8,
        is_context_only_request=False,
        is_disagg_generation_transmission_in_progress=True,
    )
    harness.active.append(req)
    wrapper.request_and_receive_async(req)
    req.py_kv_transfer_start_time = 0.0
    monkeypatch.setattr(
        "tensorrt_llm._torch.disaggregation.orchestration.coordinator.time.monotonic", lambda: 2.0
    )
    with monkeypatch.context() as patch:
        refuse = Mock(return_value=False)
        patch.setattr(harness.transceiver, "cancel_request", refuse)
        harness.coordinator.poll_gen_transfers()
        refuse.assert_called_once_with(req)
    assert req.py_kv_transfer_timed_out
    assert req.state == LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS
    assert [name for name, _ in events] == ["trtllm::kv_transfer_submit"]

    harness.coordinator.poll_gen_transfers()  # Retry pacing skips one poll.
    harness.coordinator.poll_gen_transfers()
    assert req.state == LlmRequestState.DISAGG_TRANS_ERROR
    assert [name for name, _ in events] == [
        "trtllm::kv_transfer_submit",
        "trtllm::kv_transfer_failed",
    ]
    assert wrapper.cancel_request(req) is True
    assert len(events) == 2


@pytest.mark.parametrize(
    "state,event",
    [
        (LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE, "complete"),
        (LlmRequestState.DISAGG_TRANS_ERROR, "failed"),
    ],
)
def test_cpp_void_receive_is_observed_from_request_mutation(
    monkeypatch: pytest.MonkeyPatch, events: list, state: LlmRequestState, event: str
) -> None:
    req = _request()
    impl = Mock()
    impl.check_gen_transfer_status.side_effect = lambda bound: setattr(req, "state", state)
    backend = object.__new__(BindKvCacheTransceiver)
    backend.impl = impl
    backend.kv_transfer_timeout_ms = None
    wrapper = _wrap(backend, monkeypatch)
    wrapper.request_and_receive_async(req)
    result = wrapper.check_gen_transfer_status(0)
    assert result == GenTransferStatus([], [], [])
    assert events[-1][0] == f"trtllm::kv_transfer_{event}"
    assert not wrapper._records


@pytest.mark.parametrize("failed", [False, True])
def test_cancellation_false_keeps_observation_until_safe_true(
    monkeypatch: pytest.MonkeyPatch, events: list, failed: bool
) -> None:
    """Verify refused cancellation keeps the observation until safe
    cancellation.
    """
    backend = _ScriptedTransceiver()
    wrapper = _wrap(backend, monkeypatch)
    req = _request()
    wrapper.respond_and_send_async(req)
    assert wrapper.cancel_request(req) is False
    assert wrapper.cancel_request(req) is False
    assert len(events) == 1 and id(req) in backend.observed
    if failed:
        req.state = LlmRequestState.DISAGG_TRANS_ERROR
    assert wrapper.cancel_request(req) is True
    assert events[-1][0] == "trtllm::kv_transfer_cancelled"
    assert not wrapper._records and not backend.observed


@pytest.mark.parametrize("outcome", ["accepted", "failed", "error"])
def test_v2_logical_cancellation_preserves_fence_and_pending_observation(
    monkeypatch: pytest.MonkeyPatch, events: list, outcome: str
) -> None:
    """Keep real V2 logical cancellation independent of physical retirement."""
    owner = _v2_owner()
    owner._fp4_mla_bridge_enabled = True
    owner._send_sessions = {}
    owner._recv_sessions = {}
    owner._recv_reqs = {}
    owner._cancelled_receive_fences = {}
    retained: list[tuple[object, str]] = []
    retirement = SimpleNamespace(
        retain_unproven=lambda request, reason: retained.append((request, reason))
    )
    error = RuntimeError("receive retirement unavailable")

    def create_retirement(request_id: int) -> SimpleNamespace:
        assert request_id == 17
        if outcome == "error":
            raise error
        return retirement

    owner._transfer_worker = SimpleNamespace(create_receive_retirement=create_retirement)
    monkeypatch.setattr(
        owner,
        "request_and_receive_async",
        lambda request: setattr(
            request, "state", LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS
        ),
    )
    wrapper = _wrap(owner, monkeypatch)
    req = _request()
    wrapper.request_and_receive_async(req)
    record = wrapper._records[(id(req), "recv")]
    if outcome == "failed":
        req.state = LlmRequestState.DISAGG_TRANS_ERROR
    ready = object()

    if outcome == "error":
        with pytest.raises(RuntimeError) as caught:
            wrapper.cancel_gen_logically(req, ready)
        assert caught.value is error
        assert not owner._cancelled_receive_fences and not owner._recv_reqs
    else:
        failed = outcome == "failed"
        expected = ReceiveCancellation.FAILED if failed else ReceiveCancellation.CANCELLED
        assert wrapper.cancel_gen_logically(req, ready, prior_failure=failed) is expected
        fence = owner._cancelled_receive_fences[17][req.py_request_id]
        assert fence.events == [ready]
        assert fence.owner is retirement
        assert owner._recv_reqs[17] is req
        assert retained == [(req, "cancelled receive admission")]
        assert wrapper.has_inflight_transfer(req)

    assert wrapper._records[(id(req), "recv")] is record
    assert [name for name, _ in events] == ["trtllm::kv_transfer_submit"]


@pytest.mark.parametrize(
    ("peer_failed", "terminal"),
    [(False, "trtllm::kv_transfer_cancelled"), (True, "trtllm::kv_transfer_failed")],
)
def test_v2_group_receive_cancellation_traces_agreed_outcome(
    monkeypatch: pytest.MonkeyPatch, events: list, peer_failed: bool, terminal: str
) -> None:
    """Report the peer vote after safe retirement, before the coordinator updates request state."""
    owner = _v2_owner()
    owner._context_first_ownership = True
    owner._recv_sessions = {}
    owner._recv_reqs = {}
    monkeypatch.setattr(owner, "request_and_receive_async", lambda req: None)
    wrapper = _wrap(owner, monkeypatch)
    req = _request()
    req.is_generation_only_request = True
    req.is_context_only_request = False
    req.py_disaggregated_params.schedule_style = DisaggScheduleStyle.CONTEXT_FIRST
    req.py_kv_receive_cancel_outcome = None
    req.state = LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS
    wrapper.request_and_receive_async(req)

    assert wrapper.cancel_request(req) is False
    owner._progress_cancelled_gen_receives(
        [
            {17: ReceiveCancellationVote(prior_failure=False, access_ended=True)},
            {17: ReceiveCancellationVote(prior_failure=peer_failed, access_ended=True)},
        ]
    )
    assert req.state == LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS
    assert wrapper.cancel_request(req) is True
    assert wrapper.cancel_request(req) is True
    assert [name for name, _ in events] == ["trtllm::kv_transfer_submit", terminal]
    assert not wrapper._records


def test_v2_failed_receive_safe_cancellation_preserves_failure(
    monkeypatch: pytest.MonkeyPatch, events: list
) -> None:
    """Verify real V2 cancellation preserves the failed receive outcome once."""
    owner = _v2_owner()
    owner._fp4_mla_bridge_enabled = True
    owner._wait_reqs = {}
    owner._send_sessions = {}
    owner._recv_sessions = {}
    owner._recv_reqs = {}
    monkeypatch.setattr(
        owner,
        "request_and_receive_async",
        lambda request: setattr(
            request, "state", LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS
        ),
    )
    wrapper = _wrap(owner, monkeypatch)
    req = _request()
    wrapper.request_and_receive_async(req)
    session = Mock(status=SessionStatus.ERROR)
    session.has_transferring_tasks.return_value = False
    session.close.return_value = True
    owner._recv_sessions[17] = session
    owner._recv_reqs[17] = req
    assert req.state == LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS
    assert wrapper.has_inflight_transfer(req)

    assert wrapper.cancel_request(req) is True
    assert req.state == LlmRequestState.DISAGG_TRANS_ERROR
    assert not wrapper.has_inflight_transfer(req)
    assert wrapper.cancel_request(req) is True
    session.cancel_local.assert_called_once_with()
    session.notify_cancel.assert_called_once_with()
    session.cancel.assert_not_called()
    session.close.assert_called_once_with()
    assert [name for name, _ in events] == [
        "trtllm::kv_transfer_submit",
        "trtllm::kv_transfer_failed",
    ]
    assert events[0][1] == events[1][1]
    assert not wrapper._records


@pytest.mark.parametrize(
    "error_at", ["never", "before_cancel", "after_cancel", "deadline", "near_deadline"]
)
@pytest.mark.parametrize("retirement_path", ["cancel", "poll"])
def test_v2_send_cancellation_preserves_retirement_outcome(
    monkeypatch: pytest.MonkeyPatch,
    events: list,
    error_at: str,
    retirement_path: str,
    request: pytest.FixtureRequest,
) -> None:
    """Keep the first logical outcome while real retirement owns a writer claim."""
    owner = _v2_owner()
    owner._wait_reqs = {}
    owner._send_sessions = {}
    owner._send_reqs = {}
    owner._recv_sessions = {}
    owner._recv_reqs = {}
    owner._ever_had_send_session = True
    owner._dist = Mock()
    owner._transfer_worker = Mock()
    owner._ctx_need_tp_sync = False
    owner._ctx_need_pp_sync = False
    monkeypatch.setattr(
        owner,
        "respond_and_send_async",
        lambda request: setattr(request, "state", LlmRequestState.DISAGG_CONTEXT_TRANS_IN_PROGRESS),
    )
    wrapper = _wrap(owner, monkeypatch)
    req = _request()
    wrapper.respond_and_send_async(req)
    fatal = Mock()
    watchdog = RetirementWatchdog(fatal, clock=Mock(return_value=10.0))
    request.addfinalizer(watchdog.stop)
    sender = SimpleNamespace(
        _enforce_physical_ownership=True,
        dispatch_task=Mock(),
        _get_req_info=Mock(return_value=None),
        setup_session=Mock(),
        clear_session=Mock(),
        send_cancel_to_receivers=Mock(),
    )
    session = TxSession(
        req.request_id,
        DisaggregatedParams(
            disagg_request_id=17, schedule_style=DisaggScheduleStyle.GENERATION_FIRST
        ),
        sender,
        prompt_embeds_digest=None,
        overall_timeout_s=5.0,
        retirement_watchdog=watchdog,
    )
    request.addfinalizer(session.close)
    aux = session.send_aux()
    aux.status = TaskStatus.TRANSFERRING
    assert aux.begin_physical_operation(0)
    aux.begin_backend_submission(0, Mock())
    aux.record_backend_submission(0, Mock())
    request.addfinalizer(lambda: aux.retire_backend_done_physical_operation(0))
    owner._send_sessions[17] = session
    owner._send_reqs[17] = req
    failed = error_at == "before_cancel"
    req.py_kv_transfer_timed_out = error_at == "deadline"
    terminal = "failed" if failed or req.py_kv_transfer_timed_out else "cancelled"
    if failed:
        session.set_exception("original send failure")
    original_outcome = session._logical_outcomes.terminal
    if error_at == "near_deadline":
        # Cancellation must get the last clock sample before the deadline at 15.0.
        ticks = iter([14.999])
        watchdog.clock = lambda: next(ticks, 15.0)

    assert wrapper.cancel_request(req) is False
    if error_at == "after_cancel":
        session.set_exception("late auxiliary worker failure")
    assert (session.exception is not None) is (error_at in ("before_cancel", "after_cancel"))
    assert session.committed_failure is failed
    assert not session.resources_drained()
    assert not wrapper.check_context_transfer_status(0).error_request_ids
    assert session._terminal_status is SessionStatus.CANCELLED
    expected_status = SessionStatus.ERROR if failed else SessionStatus.CANCELLED
    assert session.status is expected_status
    if failed:
        assert session._logical_outcomes.terminal is original_outcome
    assert owner._send_sessions == {17: session}
    assert owner._send_reqs == {17: req}
    assert not req.py_kv_send_session_retired
    assert owner.get_send_terminal_outcome(req) is None
    assert [name for name, _ in events] == ["trtllm::kv_transfer_submit"]
    sender.clear_session.assert_not_called()

    assert aux.retire_backend_done_physical_operation(0)
    if retirement_path == "cancel":
        assert wrapper.cancel_request(req) is True
    else:
        # Pipeline teardown can retire before the wrapper's next status poll.
        owner._retire_send_session(17, req, outcome="cancelled")
        assert owner.get_send_terminal_outcome(req) == terminal
        result = wrapper.check_context_transfer_status(0)
        assert result.completed_request_ids == []
        assert result.error_request_ids == []
    assert wrapper.cancel_request(req) is True
    assert not wrapper.check_context_transfer_status(0).error_request_ids
    assert session.status is expected_status
    assert req.state == LlmRequestState.DISAGG_CONTEXT_TRANS_IN_PROGRESS
    assert req.py_kv_send_session_retired
    assert owner._send_sessions == {}
    assert owner._send_reqs == {}
    assert owner.get_send_terminal_outcome(req) is None
    assert not owner._profile_send_observers
    assert not wrapper._records
    assert [name for name, _ in events] == [
        "trtllm::kv_transfer_submit",
        f"trtllm::kv_transfer_{terminal}",
    ]
    assert events[0][1] == events[1][1]
    sender.setup_session.assert_called_once_with(session)
    sender.clear_session.assert_called_once_with(17)
    sender.send_cancel_to_receivers.assert_called_once_with(17)
    fatal.assert_not_called()


@pytest.mark.parametrize("cause", ["cancelled", "failed", "deadline"])
def test_v2_legacy_send_cancellation_preserves_retirement_outcome(
    cause: str, request: pytest.FixtureRequest
) -> None:
    """Retain native failure evidence when legacy cancellation replaces status."""
    owner = _v2_owner()
    req = _request()
    sender = SimpleNamespace(
        _enforce_physical_ownership=False,
        _context_first_ownership=False,
        _get_req_info=Mock(return_value=None),
        setup_session=Mock(),
        clear_session=Mock(),
        send_cancel_to_receivers=Mock(),
    )
    session = TxSession(
        req.request_id,
        DisaggregatedParams(disagg_request_id=17, schedule_style=DisaggScheduleStyle.CONTEXT_FIRST),
        sender,
        prompt_embeds_digest=None,
    )
    request.addfinalizer(session.close)
    assert session._retirement is None
    owner._send_sessions = {17: session}
    owner._send_reqs = {17: req}
    owner.start_send_terminal_outcome_observation(req)
    failed = cause == "failed"
    req.py_kv_transfer_timed_out = cause == "deadline"
    if failed:
        session.set_exception("original send failure")
        assert session.status is SessionStatus.ERROR

    assert session.cancel()
    assert session.status is SessionStatus.CANCELLED
    assert (session.exception is not None) is failed
    owner._retire_send_session(17, req, outcome="cancelled")

    assert owner.get_send_terminal_outcome(req) == (
        "cancelled" if cause == "cancelled" else "failed"
    )
    assert req.py_kv_send_session_retired
    assert owner._send_sessions == {}
    assert owner._send_reqs == {}
    sender.clear_session.assert_called_once_with(17)
    sender.send_cancel_to_receivers.assert_called_once_with(17)


@pytest.mark.parametrize("error_at", ["never", "before_cancel", "retirement"])
def test_v2_send_cancellation_without_session_status(
    monkeypatch: pytest.MonkeyPatch, error_at: str
) -> None:
    """Use the backend's recorded exception when it has no native status property."""
    owner = _v2_owner()
    req = _request()
    session = Mock(spec_set=["cancel", "close", "exception", "has_transferring_tasks"])
    error = RuntimeError("send failed")
    session.exception = error if error_at == "before_cancel" else None
    session.cancel.side_effect = lambda: setattr(
        session, "exception", error if error_at == "retirement" else None
    )
    session.has_transferring_tasks.return_value = False
    owner._send_sessions = {17: session}
    owner._send_reqs = {17: req}
    owner._recv_sessions = {}
    owner._wait_reqs = {}
    warning = Mock()
    monkeypatch.setattr(_profiler, "warn_profiler_failure", warning)
    owner.start_send_terminal_outcome_observation(req)

    assert owner.cancel_request(req)
    expected = "cancelled" if error_at == "never" else "failed"
    assert owner.get_send_terminal_outcome(req) == expected
    warning.assert_not_called()


@pytest.mark.parametrize("failed", [False, True], ids=["cancelled", "task-failed"])
@pytest.mark.parametrize(
    ("retirement_path", "checks_before_drain"),
    [("cancel", 2), ("poll", 2), ("peer_cancel", 2), ("direct_peer_cancel", 0)],
)
def test_v2_legacy_task_failure_survives_deferred_cancellation(
    monkeypatch: pytest.MonkeyPatch,
    events: list,
    failed: bool,
    retirement_path: str,
    checks_before_drain: int,
    request: pytest.FixtureRequest,
) -> None:
    """A failed task's ERROR status must survive cancellation until safe retirement."""
    owner = _v2_owner()
    owner._wait_reqs = {}
    owner._send_sessions = {}
    owner._send_reqs = {}
    owner._recv_sessions = {}
    owner._recv_reqs = {}
    owner._ever_had_send_session = False
    owner._ctx_need_tp_sync = False
    owner._ctx_need_pp_sync = False
    monkeypatch.setattr(
        owner,
        "respond_and_send_async",
        lambda req: setattr(req, "state", LlmRequestState.DISAGG_CONTEXT_TRANS_IN_PROGRESS),
    )
    wrapper = _wrap(owner, monkeypatch)
    req = _request()
    wrapper.respond_and_send_async(req)
    params = DisaggregatedParams(
        disagg_request_id=17, schedule_style=DisaggScheduleStyle.CONTEXT_FIRST
    )
    sender = SimpleNamespace(
        _enforce_physical_ownership=False,
        _context_first_ownership=False,
        _get_req_info=Mock(return_value=None),
        setup_session=Mock(),
        clear_session=Mock(),
        send_cancel_to_receivers=Mock(),
    )
    session = TxSession(req.request_id, params, sender, prompt_embeds_digest=None)
    request.addfinalizer(session.close)
    first = KVSendTask(None, params, slice_id=0)
    pending = KVSendTask(None, params, slice_id=1)
    first.bind_logical_outcomes(session._logical_outcomes)
    pending.bind_logical_outcomes(session._logical_outcomes)
    session.kv_tasks = [first, pending]
    pending.status = TaskStatus.TRANSFERRING
    error = RuntimeError("native send task failed")
    if failed:
        first.fail(error)
        assert session.status is SessionStatus.ERROR
    assert session.exception is None
    owner._send_sessions[17] = session
    owner._send_reqs[17] = req

    if retirement_path in ("peer_cancel", "direct_peer_cancel"):
        owner._ever_had_send_session = True
        owner._dist = Mock()
        owner._transfer_worker = Mock()
        sender._sessions_lock = Lock()
        sender._sessions = owner._send_sessions
        sender._get_session = sender._sessions.get
        Sender._handle_cancel_session(sender, [MessageType.CANCEL_SESSION, b"17"])
        assert session.cancelled_by_peer
        assert session.committed_failure is failed

    for _ in range(checks_before_drain):
        if retirement_path == "peer_cancel":
            status = wrapper.check_context_transfer_status(0)
            assert not status.cancelled_request_ids
        else:
            assert wrapper.cancel_request(req) is False
        assert session.status is SessionStatus.CANCELLED
        assert owner.get_send_terminal_outcome(req) is None
        assert owner.get_send_terminal_outcomes() == {}
        assert owner._send_sessions == {17: session}
        assert owner._send_reqs == {17: req}
        assert not req.py_kv_send_session_retired
        assert [name for name, _ in events] == ["trtllm::kv_transfer_submit"]
    sender.clear_session.assert_not_called()

    pending.complete()
    if retirement_path == "peer_cancel":
        status = wrapper.check_context_transfer_status(0)
        assert status.cancelled_request_ids == (17,)
        assert status.backend_failed_request_ids == ((17,) if failed else ())
        assert not status.error_request_ids and not status.completed_request_ids
        assert not wrapper.check_context_transfer_status(0).cancelled_request_ids
    elif retirement_path in ("cancel", "direct_peer_cancel"):
        assert wrapper.cancel_request(req) is True
    else:
        owner._retire_send_session(17, req, outcome="cancelled")
        assert owner.get_send_terminal_outcome(req) == ("failed" if failed else "cancelled")
        wrapper.check_context_transfer_status(0)
    assert wrapper.cancel_request(req) is True
    assert [name for name, _ in events] == [
        "trtllm::kv_transfer_submit",
        "trtllm::kv_transfer_failed" if failed else "trtllm::kv_transfer_cancelled",
    ]
    assert not owner._profile_send_failures
    assert not owner._profile_send_observers
    assert not owner._send_sessions and not owner._send_reqs
    assert not wrapper._records and not wrapper._records_by_status
    assert req.py_kv_send_session_retired
    assert session.exception is None
    if failed:
        assert first._exception is error
    sender.clear_session.assert_called_once_with(17)
    sender.send_cancel_to_receivers.assert_called_once_with(17)


@pytest.mark.parametrize("observed", [False, True])
@pytest.mark.parametrize("cancel_raises", [False, True])
@pytest.mark.parametrize("logical", [False, True])
def test_v2_cancel_failure_observation_preserves_native_result(
    monkeypatch: pytest.MonkeyPatch, observed: bool, cancel_raises: bool, logical: bool
) -> None:
    """Unavailable status cannot change native cancellation or add disabled reads."""
    owner = _v2_owner()
    req = _request()
    error = RuntimeError("native cancel failed")
    session = Mock(_enforce_physical_ownership=logical)
    owner._context_first_ownership = logical
    req.is_context_only_request = True
    req.py_disaggregated_params.schedule_style = DisaggScheduleStyle.CONTEXT_FIRST
    session.has_transferring_tasks.return_value = True
    if cancel_raises:
        session.cancel.side_effect = error
    status = PropertyMock(side_effect=RuntimeError("status unavailable"))
    monkeypatch.setattr(type(session), "status", status, raising=False)
    owner._send_sessions = {17: session}
    owner._send_reqs = {17: req}
    owner._recv_sessions = {}
    owner._wait_reqs = {}
    warning = Mock()
    monkeypatch.setattr(_profiler, "warn_profiler_failure", warning)
    if observed:
        owner.start_send_terminal_outcome_observation(req)

    if cancel_raises:
        with pytest.raises(RuntimeError) as caught:
            owner.cancel_request(req)
        assert caught.value is error
    else:
        assert owner.cancel_request(req) is False
    session.cancel.assert_called_once_with()
    assert owner._send_sessions == {17: session}
    assert not owner._profile_send_failures
    assert owner.get_send_terminal_outcomes() == {}
    if observed:
        status.assert_called_once_with()
        warning.assert_called_once()
    else:
        status.assert_not_called()
        warning.assert_not_called()


@pytest.mark.parametrize(
    "cleanup", ["stop", "retired", "completed", "failed", "prepare-shutdown", "shutdown"]
)
def test_v2_pending_send_failure_is_private_until_cleanup(cleanup: str) -> None:
    """Refused retirement retains the hint; each terminal cleanup releases it."""
    owner = _v2_owner()
    req = _request()
    session = Mock(_enforce_physical_ownership=True, status=SessionStatus.ERROR)
    session.has_transferring_tasks.return_value = True
    session.resources_drained.return_value = False
    session.close.return_value = True
    owner._send_sessions = {17: session}
    owner._send_reqs = {17: req}
    owner._recv_sessions = {}
    owner._recv_reqs = {}
    owner._wait_reqs = {}
    owner._transfer_worker = Mock()
    owner.start_send_terminal_outcome_observation(req)
    assert owner.cancel_request(req) is False
    assert owner._profile_send_failures == {17}
    with pytest.raises(RuntimeError):
        owner._retire_send_session(17, req, outcome="cancelled")
    assert owner._profile_send_failures == {17}
    assert owner.get_send_terminal_outcomes() == {}
    assert owner._send_sessions == {17: session} and not req.py_kv_send_session_retired
    if cleanup == "stop":
        owner.stop_send_terminal_outcome_observation(req)
        # Dropping observation does not release an in-flight resource owner.
        assert owner._send_sessions == {17: session} and not req.py_kv_send_session_retired
    else:
        session.resources_drained.return_value = True
        if cleanup == "failed":
            owner._close_failed_sessions(owner._send_sessions, owner._send_reqs, [17], True)
        elif cleanup == "shutdown":
            owner.shutdown()
        elif cleanup == "prepare-shutdown":
            owner.prepare_shutdown()
        else:
            owner._retire_send_session(17, req, outcome=cleanup)
        assert not owner._send_sessions and not owner._send_reqs
    assert not owner._profile_send_failures
    expected = (
        {17: "failed"}
        if cleanup in ("failed", "prepare-shutdown")
        else ({17: "complete"} if cleanup == "completed" else {})
    )
    assert owner.get_send_terminal_outcomes() == expected


@pytest.mark.parametrize("accessor", ["status", "exception"])
@pytest.mark.parametrize("observed", [False, True])
def test_v2_send_retirement_status_read_is_opt_in_and_observational(
    monkeypatch: pytest.MonkeyPatch, observed: bool, accessor: str
) -> None:
    """A failing status accessor cannot alter retirement or the unobserved path."""
    owner = _v2_owner()
    req = _request()
    session = Mock(_enforce_physical_ownership=False, status=SessionStatus.CANCELLED)
    status = PropertyMock(side_effect=RuntimeError("status evidence unavailable"))
    monkeypatch.setattr(type(session), accessor, status, raising=False)
    owner._send_sessions = {17: session}
    owner._send_reqs = {17: req}
    warning = Mock()
    monkeypatch.setattr(_profiler, "warn_profiler_failure", warning)
    if observed:
        owner.start_send_terminal_outcome_observation(req)

    owner._retire_send_session(17, req, outcome="cancelled")

    session.close.assert_called_once_with()
    assert req.py_kv_send_session_retired
    assert owner._send_sessions == {}
    assert owner._send_reqs == {}
    if observed:
        status.assert_called_once_with()
        assert owner.get_send_terminal_outcome(req) == "cancelled"
        warning.assert_called_once()
        assert warning.call_args.args[:3] == (
            "trtllm::kv_transfer",
            "kv",
            "send retirement outcome",
        )
    else:
        status.assert_not_called()
        warning.assert_not_called()
        assert owner.get_send_terminal_outcome(req) is None


def test_send_cancellation_outcome_read_failure_preserves_delegate_result(
    monkeypatch: pytest.MonkeyPatch, events: list
) -> None:
    """Failed evidence extraction must not turn a successful cancel into an error."""
    backend = _ScriptedTransceiver()
    backend.cancels = iter([True])
    wrapper = _wrap(backend, monkeypatch)
    req = _request()
    wrapper.respond_and_send_async(req)
    monkeypatch.setattr(
        backend,
        "get_send_terminal_outcome",
        Mock(side_effect=RuntimeError("outcome evidence unavailable")),
    )
    warning = Mock()
    monkeypatch.setattr(_profiler, "warn_profiler_failure", warning)

    assert wrapper.cancel_request(req) is True

    assert [name for name, _ in events] == [
        "trtllm::kv_transfer_submit",
        "trtllm::kv_transfer_cancelled",
    ]
    assert not wrapper._records
    assert not backend.observed
    warning.assert_called_once()
    assert warning.call_args.args[:3] == ("trtllm::kv_transfer", "kv", "send cancellation outcome")


def test_v2_poll_failure_settles_only_already_retired_receive(
    monkeypatch: pytest.MonkeyPatch, events: list
) -> None:
    """Observe partial V2 retirement without changing the failed poll or its retry."""
    owner = _v2_owner()
    owner._ever_had_recv_session = True
    owner._gen_need_sync = owner._gen_idle_agreed = owner._gen_idle_poll_skip = False
    owner._gen_deferred_receives = 0
    owner._gen_allgather = Mock(side_effect=AssertionError("unexpected collective"))
    owner._send_sessions = {}
    owner._recv_sessions = {}
    owner._recv_reqs = {}
    monkeypatch.delenv("TRTLLM_KVCACHE_TIME_OUTPUT_PATH", raising=False)
    monkeypatch.setattr(owner, "_need_aux_transfer", lambda req: False)
    monkeypatch.setattr(owner, "_assert_disagg_history_declared", lambda req: None)
    monkeypatch.setattr(
        owner,
        "request_and_receive_async",
        lambda req: setattr(req, "state", LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS),
    )
    wrapper = _wrap(owner, monkeypatch)
    first, second = _request(5, 17), _request(6, 18)
    for req in (first, second):
        wrapper.request_and_receive_async(req)
        req.set_kv_cache_size = Mock()
        req.set_kv_cache_transfer_local_size = Mock()
        session = Mock(
            status=SessionStatus.TRANSFERRED,
            transfer_end_time=None,
            kv_cache_size_bytes=0,
            _enforce_physical_ownership=False,
        )
        session.is_completed.return_value = True
        session.wait_complete.return_value = WaitResult.COMPLETED
        session.kv_write_verified.return_value = True
        session.close.return_value = req is first
        owner._recv_sessions[req.py_request_id] = session
        owner._recv_reqs[req.py_request_id] = req
    first_session, second_session = owner._recv_sessions.values()
    delegate_errors: list[RuntimeError] = []
    poll = owner.check_gen_transfer_status

    def observed_poll(bound: int | None) -> GenTransferStatus:
        try:
            return poll(bound)
        except RuntimeError as error:
            delegate_errors.append(error)
            raise

    monkeypatch.setattr(owner, "check_gen_transfer_status", observed_poll)
    with pytest.raises(RuntimeError, match="session close refused") as raised:
        wrapper.check_gen_transfer_status(0)
    assert raised.value is delegate_errors[0]
    assert first.state == LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE
    assert second.state == LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS
    assert owner._recv_reqs == {18: second}
    assert wrapper.transfer_resource_ownership(first) is False
    assert wrapper.transfer_resource_ownership(second) is True
    assert set(wrapper._records) == {(id(second), "recv")}
    assert [name for name, _ in events] == [
        "trtllm::kv_transfer_submit",
        "trtllm::kv_transfer_submit",
        "trtllm::kv_transfer_complete",
    ]
    assert events[2][1] == events[0][1]
    first_session.close.assert_called_once_with()
    second_session.close.assert_called_once_with()

    second_session.close.return_value = True
    assert wrapper.check_gen_transfer_status(0).completed_request_ids == [18]
    assert wrapper.check_gen_transfer_status(0).completed_request_ids == []
    assert [name for name, _ in events[2:]] == ["trtllm::kv_transfer_complete"] * 2
    assert events[3][1] == events[1][1]
    assert not wrapper._records and not owner._recv_sessions
    first_session.close.assert_called_once_with()
    assert second_session.close.call_count == 2
    owner._gen_allgather.assert_not_called()


@pytest.mark.parametrize(
    "observation", ["inflight", "owned", "unknown", "ownership-error", "metadata-error"]
)
def test_receive_poll_failure_preserves_error_when_retirement_is_unproven_or_observation_fails(
    monkeypatch: pytest.MonkeyPatch, events: list, observation: str
) -> None:
    """Preserve the poll error and require terminal state plus explicit release."""
    backend = _ScriptedTransceiver()
    wrapper = _wrap(backend, monkeypatch)
    req = _request()
    wrapper.request_and_receive_async(req)
    req.state = (
        LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS
        if observation == "inflight"
        else LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE
    )
    backend.owned = {"owned": True, "unknown": None}.get(observation, False)
    error = RuntimeError("original receive poll failure")
    backend.check_gen_transfer_status = Mock(side_effect=error)
    if observation == "ownership-error":
        monkeypatch.setattr(
            backend, "transfer_resource_ownership", Mock(side_effect=RuntimeError("ownership"))
        )
    elif observation == "metadata-error":
        monkeypatch.setattr(wrapper, "_metadata", Mock(side_effect=KeyboardInterrupt("metadata")))
    with pytest.raises(RuntimeError) as raised:
        wrapper.check_gen_transfer_status(0)
    assert raised.value is error
    assert [name for name, _ in events] == ["trtllm::kv_transfer_submit"]
    assert bool(wrapper._records) is (observation != "metadata-error")
    backend.check_gen_transfer_status.assert_called_once_with(0)


def test_receive_poll_failure_continues_after_an_observation_fails(
    monkeypatch: pytest.MonkeyPatch, events: list
) -> None:
    """Settle later released receives even when the first observation raises."""
    backend = _ScriptedTransceiver()
    wrapper = _wrap(backend, monkeypatch)
    first, second = _request(5, 17), _request(6, 18)
    for req in (first, second):
        wrapper.request_and_receive_async(req)
        req.state = LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE
    error = RuntimeError("original receive poll failure")
    backend.check_gen_transfer_status = Mock(side_effect=error)
    backend.transfer_resource_ownership = Mock(return_value=False)
    metadata = wrapper._metadata

    def failing_first_metadata(record):
        if record.key == (id(first), "recv"):
            raise KeyboardInterrupt("first observation")
        return metadata(record)

    monkeypatch.setattr(wrapper, "_metadata", failing_first_metadata)
    with pytest.raises(RuntimeError) as raised:
        wrapper.check_gen_transfer_status(0)
    assert raised.value is error
    assert [name for name, _ in events] == [
        "trtllm::kv_transfer_submit",
        "trtllm::kv_transfer_submit",
        "trtllm::kv_transfer_complete",
    ]
    assert events[2][1] == events[1][1]
    assert not wrapper._records
    backend.check_gen_transfer_status.assert_called_once_with(0)
    assert backend.transfer_resource_ownership.call_count == 2


def test_cancelled_receive_status_preserves_existing_failure_once(
    monkeypatch: pytest.MonkeyPatch, events: list
) -> None:
    """Verify a safely cancelled receive with an error still emits failure
    once.
    """
    backend = FakeKvCacheTransceiver()
    wrapper = _wrap(backend, monkeypatch)
    req = _request()
    wrapper.request_and_receive_async(req)
    req.state = LlmRequestState.DISAGG_TRANS_ERROR
    backend.finish_recv(req, "cancel")

    assert wrapper.check_gen_transfer_status(0) == GenTransferStatus([], [], [req])
    assert req.state == LlmRequestState.DISAGG_TRANS_ERROR
    assert wrapper.check_gen_transfer_status(0) == GenTransferStatus([], [], [])
    assert wrapper.cancel_request(req) is True
    assert [name for name, _ in events] == [
        "trtllm::kv_transfer_submit",
        "trtllm::kv_transfer_failed",
    ]
    assert events[0][1] == events[1][1]
    assert not wrapper._records


def test_precise_owner_outcome_overrides_ambiguous_bridge_error(
    monkeypatch: pytest.MonkeyPatch, events: list
) -> None:
    backend = _ScriptedTransceiver()
    backend.check_context_transfer_status = lambda bound, mark_complete=False: CtxTransferStatus(
        [], [17]
    )
    wrapper = _wrap(backend, monkeypatch)
    req = _request()
    wrapper.respond_and_send_async(req)
    backend.send_terminal = "cancelled"
    result = wrapper.check_context_transfer_status(0)
    assert result == CtxTransferStatus([], [17])
    assert events[-1][0] == "trtllm::kv_transfer_cancelled"
    assert not backend.observed


def test_retired_boolean_is_not_a_cancellation_oracle(
    monkeypatch: pytest.MonkeyPatch, events: list
) -> None:
    backend = _ScriptedTransceiver()
    wrapper = _wrap(backend, monkeypatch)
    wrapper.respond_and_send_async(_request())
    wrapper.check_context_transfer_status(0)
    assert len(events) == 1
    assert wrapper._records


@pytest.mark.parametrize("ownership,pending", [(False, False), (True, True), (None, True)])
def test_submission_failure_preserves_partial_or_unknown_admission(
    monkeypatch: pytest.MonkeyPatch, events: list, ownership: bool | None, pending: bool
) -> None:
    """Verify failed admission retains observations while ownership is
    unresolved.
    """
    backend = _ScriptedTransceiver()
    backend.owned = ownership
    backend.submit_error = RuntimeError("admission failed")
    wrapper = _wrap(backend, monkeypatch)
    req = _request()
    with pytest.raises(RuntimeError) as caught:
        wrapper.respond_and_send_async(req)
    assert caught.value is backend.submit_error
    assert bool(wrapper._records) is pending
    assert bool(backend.observed) is pending
    if pending:
        backend.send_terminal = "failed"
        wrapper.check_context_transfer_status(0)
        assert events[-1][0] == "trtllm::kv_transfer_failed"
        assert not wrapper._records and not backend.observed


@pytest.mark.parametrize("prepare_first", [False, True])
def test_shutdown_preserves_ready_v2_send_outcome_after_partial_poll_failure(
    monkeypatch: pytest.MonkeyPatch, events: list, prepare_first: bool
) -> None:
    """Preserve both send outcomes across a refused close and a shutdown retry."""
    owner = _v2_owner()
    owner._ever_had_send_session = True
    owner._ctx_need_tp_sync = owner._ctx_need_pp_sync = False
    owner._dist = SimpleNamespace(tp_allgather=Mock(side_effect=AssertionError("collective")))
    owner._shutdown_complete = False
    owner._send_sessions, owner._send_reqs, owner._recv_sessions, owner._recv_reqs = {}, {}, {}, {}
    owner._transfer_worker = Mock()
    wrapper = _wrap(owner, monkeypatch)
    first, second = _request(5, 17), _request(6, 18)
    sessions = []
    for req, failed in ((first, False), (second, True)):
        session = Mock(
            status=SessionStatus.ERROR if failed else SessionStatus.TRANSFERRED,
            _enforce_physical_ownership=True,
        )
        session.is_completed.return_value = not failed
        session.has_failed.return_value = failed
        session.resources_drained.return_value = True
        session.wait_complete.return_value = WaitResult.FAILED if failed else WaitResult.COMPLETED
        session.has_transferring_tasks.return_value = False
        session.close.return_value = not failed

        def admit(request: SimpleNamespace, native_session: object = session) -> None:
            owner._send_sessions[request.py_request_id] = native_session
            owner._send_reqs[request.py_request_id] = request

        monkeypatch.setattr(owner, "respond_and_send_async", admit)
        wrapper.respond_and_send_async(req)
        sessions.append(session)

    with pytest.raises(RuntimeError, match="session close refused"):
        wrapper.check_context_transfer_status(0)
    assert owner.get_send_terminal_outcomes() == {17: "complete"}
    assert len(wrapper._records) == 2
    with pytest.raises(RuntimeError, match="session close refused"):
        wrapper.shutdown()
    assert len(events) == 2
    sessions[1].close.return_value = True
    if prepare_first:
        wrapper.prepare_shutdown()
    wrapper.shutdown()
    wrapper.shutdown()

    assert [name for name, _ in events] == [
        "trtllm::kv_transfer_submit",
        "trtllm::kv_transfer_submit",
        "trtllm::kv_transfer_complete",
        "trtllm::kv_transfer_failed",
    ]
    assert events[2][1] == events[0][1] and events[3][1] == events[1][1]
    assert not wrapper._records and not owner.get_send_terminal_outcomes()
    assert not owner._send_sessions and not owner._send_reqs
    sessions[0].close.assert_called_once_with()
    assert sessions[1].close.call_count == 3
    owner._transfer_worker.shutdown.assert_called_once_with()
    owner._dist.tp_allgather.assert_not_called()


def test_native_noop_shutdown_drops_observation_without_claiming_retirement(
    monkeypatch: pytest.MonkeyPatch, events: list
) -> None:
    """An inherited no-op shutdown supplies no evidence about native sends."""
    backend = object.__new__(BindKvCacheTransceiver)
    backend.impl = _NativeSendBoundary()
    backend.kv_transfer_timeout_ms = None
    wrapper = _wrap(backend, monkeypatch)
    req = _request()
    wrapper.respond_and_send_async(req)
    assert BindKvCacheTransceiver.shutdown is KvCacheTransceiver.shutdown
    assert backend.transfer_resource_ownership(req) is None

    wrapper.shutdown()
    wrapper.shutdown()

    assert backend.impl.pending == {req.request_id}
    assert [name for name, _ in events] == ["trtllm::kv_transfer_submit"]
    assert not wrapper._records and not wrapper._records_by_status


def test_shutdown_failure_preserves_observations_and_original_error_for_retry(
    monkeypatch: pytest.MonkeyPatch, events: list
) -> None:
    """Verify failed shutdown retains observations and the original retryable
    error.
    """
    backend = _ScriptedTransceiver()
    wrapper = _wrap(backend, monkeypatch)
    wrapper.respond_and_send_async(_request())
    backend.shutdown_error = RuntimeError("physical owner remains")
    with pytest.raises(RuntimeError) as caught:
        wrapper.shutdown()
    assert caught.value is backend.shutdown_error
    assert wrapper._records and backend.observed and len(events) == 1
    backend.shutdown_error = None
    wrapper.shutdown()
    wrapper.shutdown()
    assert not wrapper._records and not backend.observed
    assert len(events) == 2 and events[-1][0] == "trtllm::kv_transfer_cancelled"
    assert backend.call_log.count("shutdown") == 3


@pytest.mark.parametrize("preparation_fails", [False, True])
def test_shutdown_preparation_preserves_observations_and_cache_release_order(
    monkeypatch: pytest.MonkeyPatch, events: list, preparation_fails: bool
) -> None:
    """Keep pending observations until shutdown after preparation and cache release."""
    backend = _ScriptedTransceiver()
    wrapper = _wrap(backend, monkeypatch)
    wrapper.respond_and_send_async(_request())
    records = dict(wrapper._records)
    observed = set(backend.observed)
    error = RuntimeError("preparation retains cache ownership") if preparation_fails else None

    def prepare() -> None:
        backend.call_log.append("prepare_shutdown")
        if error is not None:
            raise error

    monkeypatch.setattr(backend, "prepare_shutdown", prepare)
    if preparation_fails:
        with pytest.raises(RuntimeError) as caught:
            wrapper.prepare_shutdown()
        assert caught.value is error
        assert wrapper._records == records and backend.observed == observed and len(events) == 1
        assert backend.call_log == ["send", "prepare_shutdown"]
        error = None

    assert wrapper.prepare_shutdown() is None
    assert wrapper._records == records and backend.observed == observed and len(events) == 1
    expected = ["send"] + ["prepare_shutdown"] * (2 if preparation_fails else 1)
    assert backend.call_log == expected
    backend.call_log.append("cache_release")
    wrapper.shutdown()
    assert backend.call_log == expected + ["cache_release", "shutdown"]
    assert not wrapper._records and not backend.observed
    assert len(events) == 2 and events[-1][0] == "trtllm::kv_transfer_cancelled"


def test_duplicates_still_delegate_without_duplicate_submit(
    monkeypatch: pytest.MonkeyPatch, events: list
) -> None:
    backend = _ScriptedTransceiver()
    wrapper = _wrap(backend, monkeypatch)
    req = _request()
    wrapper.respond_and_send_async(req)
    wrapper.respond_and_send_async(req)
    assert backend.call_log == ["send", "send"]
    assert len(events) == 1


def test_backend_duplicate_rejection_preserves_original_pending_record(
    monkeypatch: pytest.MonkeyPatch, events: list
) -> None:
    """Verify duplicate admission failure preserves the first pending
    observation.
    """
    wrapper = _wrap(FakeKvCacheTransceiver(), monkeypatch)
    req = _request()
    wrapper.respond_and_send_async(req)
    with pytest.raises(AssertionError, match="double send"):
        wrapper.respond_and_send_async(req)
    assert len(events) == 1 and wrapper._records


def test_numeric_alias_domains_and_directions_do_not_overwrite(
    monkeypatch: pytest.MonkeyPatch, events: list
) -> None:
    """Verify overlapping numeric aliases keep separate send and receive
    records.
    """
    backend = FakeKvCacheTransceiver()
    wrapper = _wrap(backend, monkeypatch)
    first, second = _request(5, 17), _request(17, 23)
    wrapper.respond_and_send_async(first)
    wrapper.respond_and_send_async(second)
    wrapper.request_and_receive_async(first)
    backend.finish_send(first)
    wrapper.check_context_transfer_status(0)
    assert len(wrapper._records) == 2
    backend.finish_send(second)
    wrapper.check_context_transfer_status(0)
    backend.finish_recv(first)
    wrapper.check_gen_transfer_status(0)
    assert not wrapper._records
    assert [
        decode_profiler_metadata(payload)[1]["kv.request_id"]
        for name, payload in events
        if name.endswith("complete")
    ] == [5, 17, 5]


@pytest.mark.parametrize("transfer_id,ctx_id,want", [(None, 23, 23), (None, None, 5), (0, 23, 0)])
def test_transfer_fallback_does_not_change_status_identity(
    monkeypatch: pytest.MonkeyPatch,
    events: list,
    transfer_id: int | None,
    ctx_id: int | None,
    want: int,
) -> None:
    backend = FakeKvCacheTransceiver()
    wrapper = _wrap(backend, monkeypatch)
    req = _request(5, transfer_id, ctx_id)
    wrapper.respond_and_send_async(req)
    backend.finish_send(req)
    wrapper.check_context_transfer_status(0)
    assert decode_profiler_metadata(events[0][1])[1]["kv.transfer_id"] == want
    assert not wrapper._records


@pytest.mark.parametrize("bound,mark", [(None, False), (0, True), (2, False)])
def test_poll_arguments_and_empty_record_calls_preserve_rank_symmetry(
    monkeypatch: pytest.MonkeyPatch, bound: int | None, mark: bool
) -> None:
    backend = _ScriptedTransceiver()
    wrapper = _wrap(backend, monkeypatch)
    status = wrapper.check_context_transfer_status(bound, mark)
    assert status == CtxTransferStatus([], [])
    assert backend.polls == [("context", bound, mark)]


@pytest.mark.parametrize("reads_unique_tokens", [False, True])
def test_all_resource_capabilities_are_delegated(
    monkeypatch: pytest.MonkeyPatch, reads_unique_tokens: bool
) -> None:
    """Verify the wrapper preserves every resource-owner capability result."""
    backend = _ScriptedTransceiver()
    backend.owned = True
    reads_tokens = PropertyMock(return_value=reads_unique_tokens)
    monkeypatch.setattr(type(backend), "reads_unique_tokens", reads_tokens)
    wrapper = _wrap(backend, monkeypatch)
    assert wrapper.reads_unique_tokens is reads_unique_tokens
    reads_tokens.assert_called_once_with()
    assert isinstance(wrapper, KvCacheTransceiver)
    assert wrapper.kv_transfer_timeout_ms == 123
    backend.kv_transfer_timeout_ms = None
    assert wrapper.kv_transfer_timeout_ms is None
    assert wrapper.pipeline_transfer_enabled and not wrapper.consumes_transfer_buffer
    req = _request()
    assert wrapper.has_inflight_transfer(req) and wrapper.has_retired_send_session(req)
    assert (
        wrapper.has_poisoned_transfer_buffer() and wrapper.supports_inflight_request_cancellation()
    )
    assert wrapper.get_data_transceiver_state() == b"native-state"
    assert wrapper.get_status_dump() == "native-status"
    assert wrapper.get_disaggregated_params() == {}
    assert wrapper.check_gen_transfer_complete()
    wrapper.prepare_context_requests([req])
    req.context_current_position = req.prompt_len
    wrapper.commit_blocks_for_reuse(req)
    assert backend.call_log[-2:] == ["prepare_context_requests:[17]", "commit_blocks_for_reuse:17"]


def test_receive_cancellation_progress_is_forwarded(monkeypatch: pytest.MonkeyPatch) -> None:
    """Preserve the owner's admission, pending-vote and poll-wakeup decisions."""
    backend = Mock(spec=KvCacheTransceiver)
    wrapper = _wrap(backend, monkeypatch)
    req = _request()
    backend.supports_no_context_gen_cancellation.return_value = True
    assert wrapper.supports_no_context_gen_cancellation(req) is True
    backend.supports_no_context_gen_cancellation.assert_called_once_with(req)
    for name, value in (
        ("reap_sync_receives", True),
        ("has_cancelling_gen_pages", True),
        ("supports_group_receive_cancellation", True),
        ("has_pending_gen_cancellation_vote", True),
        ("take_receive_cancellation_intents", {17: True}),
        ("closed_gen_admission_ids", frozenset({17})),
        ("wake_gen_cancellation_poll", None),
    ):
        method = getattr(backend, name)
        method.return_value = value
        assert getattr(wrapper, name)() is value
        method.assert_called_once_with()


def test_wrapper_overrides_every_public_transceiver_method(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify the wrapper explicitly implements the public transceiver
    contract.
    """
    wrapper = _wrap(FakeKvCacheTransceiver(), monkeypatch)
    public_members = {
        name
        for name, member in vars(KvCacheTransceiver).items()
        if not name.startswith("_") and (callable(member) or isinstance(member, property))
    }
    missing = public_members - vars(type(wrapper)).keys()
    assert not missing, f"Wrapper inherits transceiver defaults: {sorted(missing)}"


@pytest.mark.parametrize("accepted", [False, True])
def test_execution_stream_registration_reaches_v2_worker(
    monkeypatch: pytest.MonkeyPatch, accepted: bool
) -> None:
    """Forward the executor's stream even outside a profiling window."""
    backend = _v2_owner()
    register = Mock(return_value=accepted)
    backend._transfer_worker = SimpleNamespace(set_scatter_order_stream=register)
    wrapper = _wrap(backend, monkeypatch)
    stream = SimpleNamespace(cuda_stream=0x5150)

    assert wrapper.set_execution_stream(stream) is accepted
    register.assert_called_once_with(stream.cuda_stream)


def test_context_peer_readiness_tracks_backend_session(monkeypatch: pytest.MonkeyPatch) -> None:
    """Preserve the backend's peer-wait and timeout-start observations."""
    backend = _v2_owner()
    session = SimpleNamespace(status=SessionStatus.INIT, receiver_ready=False, peer_ready_time=None)
    backend._send_sessions = {17: session}
    wrapper = _wrap(backend, monkeypatch)
    req = _request()

    assert wrapper.context_transfer_is_waiting_for_peer(req) is True
    assert wrapper.context_transfer_peer_ready_time(req) is None

    session.status = SessionStatus.TRANSFERRING
    session.receiver_ready = True
    session.peer_ready_time = 7.25
    assert wrapper.context_transfer_is_waiting_for_peer(req) is False
    assert wrapper.context_transfer_peer_ready_time(req) == 7.25

    backend._send_sessions.clear()
    assert wrapper.context_transfer_is_waiting_for_peer(req) is False
    assert wrapper.context_transfer_peer_ready_time(req) is None


@pytest.mark.parametrize(
    "method", ["context_transfer_is_waiting_for_peer", "context_transfer_peer_ready_time"]
)
def test_context_peer_readiness_errors_are_preserved(
    monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    """Propagate backend readiness errors unchanged."""
    backend = Mock(spec=KvCacheTransceiver)
    wrapper = _wrap(backend, monkeypatch)
    error = RuntimeError("backend readiness failure")
    getattr(backend, method).side_effect = error
    with pytest.raises(RuntimeError) as caught:
        getattr(wrapper, method)(_request())
    assert caught.value is error


def test_deferred_receive_counts_are_forwarded(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = Mock(spec=KvCacheTransceiver)
    backend.set_gen_deferred_receives.return_value = None
    wrapper = _wrap(backend, monkeypatch)
    assert wrapper.set_gen_deferred_receives(3) is None
    assert wrapper.set_gen_deferred_receives(0) is None
    assert backend.mock_calls == [
        ("set_gen_deferred_receives", (3,), {}),
        ("set_gen_deferred_receives", (0,), {}),
    ]


@pytest.mark.parametrize("supported", [False, True])
def test_idle_cancellation_capability_is_forwarded(
    monkeypatch: pytest.MonkeyPatch, supported: bool
) -> None:
    backend = Mock(spec=KvCacheTransceiver)
    backend.supports_idle_request_cancellation.return_value = supported
    wrapper = _wrap(backend, monkeypatch)
    req = _request()
    assert wrapper.supports_idle_request_cancellation() is supported
    assert wrapper.supports_idle_request_cancellation(req=req) is supported
    assert backend.mock_calls == [
        ("supports_idle_request_cancellation", (None,), {}),
        ("supports_idle_request_cancellation", (req,), {}),
    ]


def test_deferred_receive_and_idle_cancellation_errors_are_preserved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = Mock(spec=KvCacheTransceiver)
    wrapper = _wrap(backend, monkeypatch)
    error = RuntimeError("backend failure")
    backend.set_gen_deferred_receives.side_effect = error
    backend.supports_idle_request_cancellation.side_effect = error
    with pytest.raises(RuntimeError) as caught:
        wrapper.set_gen_deferred_receives(1)
    assert caught.value is error
    with pytest.raises(RuntimeError) as caught:
        wrapper.supports_idle_request_cancellation(_request())
    assert caught.value is error


@pytest.mark.parametrize("outcome,event", [("complete", "complete"), ("error", "failed")])
def test_sync_receive_settles_without_phantom_pending_record(
    monkeypatch: pytest.MonkeyPatch, events: list, outcome: str, event: str
) -> None:
    """Verify synchronous receive settles immediately without a pending
    record.
    """
    backend = FakeKvCacheTransceiver()
    req = _request()
    backend.script_sync_recv(req, outcome)
    wrapper = _wrap(backend, monkeypatch)
    wrapper.request_and_receive_sync(req)
    assert [name for name, _ in events] == [
        "trtllm::kv_transfer_sync",
        f"trtllm::kv_transfer_{event}",
    ]
    assert not wrapper._records


def test_sync_reaper_traces_each_failed_receive_when_its_writer_retires(
    monkeypatch: pytest.MonkeyPatch, events: list
) -> None:
    """A successful reap can release one destination while another writer still holds its own."""
    owner = _v2_owner()
    owner._page_table = None
    owner._send_sessions, owner._recv_sessions, owner._recv_reqs = {}, {}, {}
    requests = [_request(5, 17), _request(6, 18)]
    sessions = {
        req.py_request_id: Mock(status=SessionStatus.ERROR, _enforce_physical_ownership=False)
        for req in requests
    }
    monkeypatch.setattr(owner, "_create_cache_extent", lambda req: SimpleNamespace(local=None))
    monkeypatch.setattr(
        owner, "_open_peer_source", lambda req: Mock(session=sessions[req.py_request_id])
    )
    monkeypatch.setattr(owner, "shutdown", lambda: None)
    wrapper = _wrap(owner, monkeypatch)
    for req in requests:
        session = sessions[req.py_request_id]
        session.wait_complete.return_value = WaitResult.FAILED
        session.close.return_value = False
        wrapper.request_and_receive_sync(req)
        assert req.state == LlmRequestState.DISAGG_TRANS_ERROR
        assert wrapper.transfer_resource_ownership(req) is True

    assert wrapper.reap_sync_receives() is False
    assert [name for name, _ in events] == ["trtllm::kv_transfer_sync"] * 2
    for i, req in enumerate(requests):
        sessions[req.py_request_id].close.return_value = True
        assert wrapper.reap_sync_receives() is True
        assert wrapper.transfer_resource_ownership(req) is False
        assert events[2:] == [("trtllm::kv_transfer_failed", args) for _, args in events[: i + 1]]
        assert len(wrapper._records) == len(requests) - i - 1

    assert wrapper.reap_sync_receives() is False
    wrapper.shutdown()
    assert len(events) == 4


def test_inactive_profiler_never_extracts_payload(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = FakeKvCacheTransceiver()
    wrapper = _wrap(backend, monkeypatch)
    req = _request()
    del req.prompt_len
    monkeypatch.setattr(torch.autograd, "_profiler_enabled", lambda: False)
    encode = Mock(side_effect=AssertionError("inactive metadata"))
    monkeypatch.setattr(_profiler, "encode_metadata", encode)
    wrapper.respond_and_send_async(req)
    assert not wrapper._records
    backend.finish_send(req)
    wrapper.check_context_transfer_status(0)
    encode.assert_not_called()
    assert not wrapper._records


@pytest.mark.parametrize(
    ("direction", "accepted", "cause", "outcome"),
    [
        ("send", True, "complete", "complete"),
        ("send", True, "cancel", "cancelled"),
        ("send", True, "timeout", "failed"),
        ("send", False, "error", "failed"),
        ("recv", True, "complete", "complete"),
        ("recv", True, "cancel", "cancelled"),
        ("recv", True, "error", "failed"),
        ("recv", False, "peer_cancel", "cancelled"),
        ("recv", False, "error", "failed"),
    ],
)
def test_native_inflight_cancel_waits_for_terminal_status(
    monkeypatch: pytest.MonkeyPatch,
    events: list,
    direction: str,
    accepted: bool,
    cause: str,
    outcome: str,
) -> None:
    """Classify native cancellation only after the status poll reports retirement."""

    def cancel(request: SimpleNamespace) -> bool:
        request.kv_cache_transfer_cancelled = accepted
        return accepted

    monkeypatch.setattr(factory, "_disagg_inflight_cancel_enabled_cache", True)
    backend = object.__new__(BindKvCacheTransceiver)
    backend.impl = Mock()
    backend.impl.cancel_request.side_effect = cancel
    backend._supports_inflight_request_cancellation = True
    backend.kv_transfer_timeout_ms = 1000
    wrapper = _wrap(backend, monkeypatch)
    req = _request()
    req.state = (
        LlmRequestState.DISAGG_CONTEXT_TRANS_IN_PROGRESS
        if direction == "send"
        else LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS
    )
    submit = (
        wrapper.respond_and_send_async if direction == "send" else wrapper.request_and_receive_async
    )
    submit(req)
    assert wrapper.cancel_request(req) is accepted
    assert len(events) == 1 and wrapper._records
    req.kv_cache_transfer_timed_out = cause == "timeout"
    req.kv_cache_transfer_failed = direction == "recv" and cause == "error"
    if direction == "send":
        backend.impl.check_context_transfer_status.return_value = (
            ([req.request_id], []) if cause == "complete" else ([], [req.request_id])
        )
        wrapper.check_context_transfer_status(0)
    else:
        state = (
            LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE
            if cause == "complete"
            else LlmRequestState.DISAGG_TRANS_ERROR
        )
        backend.impl.check_gen_transfer_status.side_effect = lambda bound: setattr(
            req, "state", state
        )
        wrapper.check_gen_transfer_status(0)
    assert [name for name, _ in events] == [
        "trtllm::kv_transfer_submit",
        f"trtllm::kv_transfer_{outcome}",
    ]
    assert not wrapper._records


@pytest.mark.parametrize("deadline, outcome", [(False, "cancelled"), (True, "failed")])
def test_native_legacy_send_cancel(
    monkeypatch: pytest.MonkeyPatch, events: list, deadline: bool, outcome: str
) -> None:
    """Keep the executor deadline when native cancellation retires a send immediately."""
    monkeypatch.setattr(factory, "_disagg_inflight_cancel_enabled_cache", False)
    backend = object.__new__(BindKvCacheTransceiver)
    backend.impl = Mock()
    backend.impl.cancel_request.return_value = True
    backend.kv_transfer_timeout_ms = 1000
    wrapper = _wrap(backend, monkeypatch)
    req = _request()
    wrapper.respond_and_send_async(req)
    req.py_kv_transfer_timed_out = deadline
    assert wrapper.cancel_request(req) is True
    assert [name for name, _ in events] == [
        "trtllm::kv_transfer_submit",
        f"trtllm::kv_transfer_{outcome}",
    ]
    assert not wrapper._records


def test_factory_profiled_bridge_rejection_releases_coordinator_claim(
    monkeypatch: pytest.MonkeyPatch, events: list
) -> None:
    from coordinator_harness import CoordinatorHarness, TransferRequest

    harness = CoordinatorHarness(kv_transfer_timeout_ms=1000)
    owner = _v2_owner()
    owner._fp4_mla_bridge_enabled = True
    owner._send_sessions = {}
    owner._send_reqs = {}
    owner._recv_sessions = {}
    owner._enable_pipelined_transfer = False
    owner.kv_transfer_timeout_ms = 1000
    constructor = Mock(return_value=owner)
    select_regions(monkeypatch, "kv")
    monkeypatch.setattr(
        "tensorrt_llm._torch.disaggregation.transceiver.KvCacheTransceiverV2", constructor
    )
    wrapped = factory.create_kv_cache_transceiver(
        SimpleNamespace(rank=0),
        None,
        object.__new__(factory.KVCacheManagerV2),
        None,
        CacheTransceiverConfig(backend="NIXL", transceiver_runtime="PYTHON"),
    )
    assert isinstance(wrapped, _ProfiledKvCacheTransceiver)
    harness.coordinator._transceiver = wrapped
    request = TransferRequest(1, prompt_len=128, py_kv_send_session_retired=False)
    harness.active.append(request)
    harness.send(request)
    assert not harness.in_transfer(request)
    assert request.py_kv_transfer_start_time is None
    assert request.state == LlmRequestState.DISAGG_TRANS_ERROR
    assert not wrapped._records


def test_profile_window_end_keeps_inactive_calls_constant_time(
    monkeypatch: pytest.MonkeyPatch, events: list
) -> None:
    """Verify inactive calls avoid scanning the emptied observation table."""

    class NoEmptyScan(dict):
        def values(self) -> ValuesView[object]:
            assert self, "inactive empty-record traversal"
            return super().values()

    backend = _ScriptedTransceiver()
    wrapper = _wrap(backend, monkeypatch)
    wrapper._records = NoEmptyScan()
    send = _request(5, 17)
    receive = _request(6, 18)
    references = [weakref.ref(send), weakref.ref(receive)]
    wrapper.respond_and_send_async(send)
    wrapper.request_and_receive_async(receive)
    assert len(wrapper._records_by_status) == 2
    assert len(wrapper._receive_state_records) == 1
    assert backend.observed == {id(send)}
    backend.finish_recv(receive)
    monkeypatch.setattr(torch.autograd, "_profiler_enabled", lambda: False)
    assert wrapper.check_gen_transfer_status(0).completed_request_ids == [18]
    assert not wrapper._records
    assert not wrapper._records_by_status
    assert not wrapper._receive_state_records
    assert not backend.observed and not backend.observed_status_ids
    del send, receive
    gc.collect()
    assert all(reference() is None for reference in references)

    for _ in range(3):
        wrapper.check_context_transfer_status(0)
        wrapper.check_gen_transfer_status(0)
    inactive = _request(7, 19)
    wrapper.respond_and_send_async(inactive)
    assert not wrapper._records and not backend.observed
    assert [name for name, _ in events] == ["trtllm::kv_transfer_submit"] * 2

    monkeypatch.setattr(torch.autograd, "_profiler_enabled", lambda: True)
    send = _request(8, 20)
    receive = _request(9, 21)
    wrapper.respond_and_send_async(send)
    wrapper.request_and_receive_async(receive)
    assert len(wrapper._records_by_status) == 2
    assert len(wrapper._receive_state_records) == 1
    backend.send_terminal = "complete"
    backend.finish_recv(receive)
    wrapper.check_context_transfer_status(0)
    wrapper.check_gen_transfer_status(0)
    assert not wrapper._records
    assert not wrapper._records_by_status
    assert not wrapper._receive_state_records
    assert not backend.observed and not backend.observed_status_ids
    assert [name for name, _ in events] == [
        "trtllm::kv_transfer_submit",
        "trtllm::kv_transfer_submit",
        "trtllm::kv_transfer_submit",
        "trtllm::kv_transfer_submit",
        "trtllm::kv_transfer_complete",
        "trtllm::kv_transfer_complete",
    ]


@pytest.mark.parametrize("direction", ["send", "recv"])
def test_pending_python_transfers_are_indexed_without_full_observation_scans(
    monkeypatch: pytest.MonkeyPatch, events: list, direction: str
) -> None:
    """Verify Python status polling uses indexes instead of scanning all
    records.
    """

    class NoFullScan(dict):
        def values(self):
            raise AssertionError("full pending-record scan")

    backend = FakeKvCacheTransceiver()
    wrapper = _wrap(backend, monkeypatch)
    submit = (
        wrapper.respond_and_send_async if direction == "send" else wrapper.request_and_receive_async
    )
    pending = [_request(rid, rid + 10000) for rid in range(1024)]
    for req in pending:
        submit(req)
    wrapper._records = NoFullScan(wrapper._records)
    extra = _request(1024, 11024)
    submit(extra)
    wrapper.check_context_transfer_status(0)
    wrapper.check_gen_transfer_status(0)
    if direction == "send":
        backend.finish_send(extra)
        wrapper.check_context_transfer_status(0)
    else:
        backend.finish_recv(extra)
        wrapper.check_gen_transfer_status(0)
    assert len(wrapper._records) == 1024
    assert len(wrapper._records_by_status) == 1024
    assert (direction, 11024) not in wrapper._records_by_status


def test_observation_registration_failure_warns_once_and_preserves_admission(
    monkeypatch: pytest.MonkeyPatch, events: list
) -> None:
    from tensorrt_llm.logger import logger

    backend = _ScriptedTransceiver()
    wrapper = _wrap(backend, monkeypatch)
    warnings = Mock()
    monkeypatch.setattr(logger, "log", warnings)
    monkeypatch.setattr(logger, "_appeared_keys", set())
    req = _request()
    del req.py_disaggregated_params
    wrapper.respond_and_send_async(req)
    wrapper.respond_and_send_async(req)
    assert backend.call_log == ["send", "send"]
    assert not wrapper._records
    warnings.assert_called_once()
    assert "registration" in warnings.call_args.args[1]


def test_send_outcome_observation_failure_warns_and_preserves_status(
    monkeypatch: pytest.MonkeyPatch, events: list
) -> None:
    backend = _ScriptedTransceiver()
    wrapper = _wrap(backend, monkeypatch)
    req = _request()
    wrapper.respond_and_send_async(req)
    backend.get_send_terminal_outcomes = Mock(side_effect=RuntimeError("outcome observation"))
    result = CtxTransferStatus([17], [])
    backend.check_context_transfer_status = lambda bound, mark_complete=False: result
    warn = Mock()
    monkeypatch.setattr(_profiler, "warn_profiler_failure", warn)
    assert wrapper.check_context_transfer_status(0) is result
    assert events[-1][0] == "trtllm::kv_transfer_complete"
    assert warn.call_args.args[:3] == ("trtllm::kv_transfer", "kv", "send outcomes")


def test_real_cpu_profiler_captures_paired_markers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify the real CPU profiler records paired submit and completion
    markers.
    """
    backend = FakeKvCacheTransceiver()
    wrapper = _wrap(backend, monkeypatch)
    req = _request()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as capture:
        wrapper.respond_and_send_async(req)
        backend.finish_send(req)
        wrapper.check_context_transfer_status(0)
    names = [event.name for event in capture.events() if event.name.startswith("trtllm::kv")]
    assert names == ["trtllm::kv_transfer_submit", "trtllm::kv_transfer_complete"]


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("runtime", ["CPP", "PYTHON"])
def test_factory_wraps_after_unchanged_runtime_selection(
    monkeypatch: pytest.MonkeyPatch, enabled: bool, runtime: str
) -> None:
    """Verify profiling wraps the resource owner after normal runtime
    selection.
    """
    backend = FakeKvCacheTransceiver()
    constructor = Mock(return_value=backend)
    select_regions(monkeypatch, *("kv",) if enabled else ())
    monkeypatch.setattr(factory, "BindKvCacheTransceiver", constructor)
    monkeypatch.setattr(
        "tensorrt_llm._torch.disaggregation.transceiver.KvCacheTransceiverV2", constructor
    )
    mapping, dist, attention = SimpleNamespace(rank=3), Mock(), Mock()
    manager = Mock(spec=factory.KVCacheManagerV2) if runtime == "PYTHON" else Mock()
    config = CacheTransceiverConfig(backend="NIXL", transceiver_runtime=runtime)
    result = factory.create_kv_cache_transceiver(mapping, dist, manager, attention, config)
    assert (result is backend) is not enabled
    expected = (
        (mapping, dist, manager, config)
        if runtime == "PYTHON"
        else (mapping, dist, manager, attention, config, None)
    )
    assert constructor.call_args.args == expected


@pytest.mark.parametrize("body_error", [None, RuntimeError("body"), KeyboardInterrupt("body")])
@pytest.mark.parametrize("active", [False, True])
def test_factory_wrapper_context_manager_preserves_shutdown_and_body_error(
    monkeypatch: pytest.MonkeyPatch, events: list, active: bool, body_error: BaseException | None
) -> None:
    """Return the factory wrapper and shut down once without suppressing body errors."""
    backend = _ScriptedTransceiver()
    select_regions(monkeypatch, "kv")
    monkeypatch.setattr(torch.autograd, "_profiler_enabled", lambda: active)
    monkeypatch.setattr(
        "tensorrt_llm._torch.disaggregation.transceiver.KvCacheTransceiverV2",
        Mock(return_value=backend),
    )
    wrapper = factory.create_kv_cache_transceiver(
        SimpleNamespace(rank=3),
        Mock(),
        Mock(spec=factory.KVCacheManagerV2),
        Mock(),
        CacheTransceiverConfig(backend="NIXL", transceiver_runtime="PYTHON"),
    )
    assert isinstance(wrapper, _ProfiledKvCacheTransceiver)
    wrapper_shutdown = Mock(wraps=wrapper.shutdown)
    backend_shutdown = Mock(wraps=backend.shutdown)
    monkeypatch.setattr(wrapper, "shutdown", wrapper_shutdown)
    monkeypatch.setattr(backend, "shutdown", backend_shutdown)
    expected = pytest.raises(type(body_error)) if body_error is not None else nullcontext()
    with expected as caught:
        with wrapper as entered:
            assert entered is wrapper and entered is not backend
            entered.respond_and_send_async(_request())
            if body_error is not None:
                raise body_error
    if body_error is not None:
        assert caught.value is body_error
    wrapper_shutdown.assert_called_once_with()
    backend_shutdown.assert_called_once_with()
    assert backend.call_log == ["send", "shutdown"]
    assert not wrapper._records and not backend.observed
    assert [name for name, _ in events] == (
        ["trtllm::kv_transfer_submit", "trtllm::kv_transfer_cancelled"] if active else []
    )


def test_v2_outcome_observation_requires_opt_in_and_safe_close() -> None:
    """Verify V2 records terminal outcomes only after opt-in and safe
    closure.
    """
    owner = _v2_owner()
    req = _request()
    session = Mock(exception=None)
    session._enforce_physical_ownership = True
    session.resources_drained.return_value = False
    owner._send_sessions = {17: session}
    owner._send_reqs = {17: req}
    getter = getattr(owner, "get_send_terminal_outcome", None)
    assert callable(getter), "safe retirement has no precise observational outcome"
    assert getter(req) is None
    owner.start_send_terminal_outcome_observation(req)
    assert owner.get_send_terminal_outcomes() == {}
    with pytest.raises(RuntimeError, match="physical resources"):
        owner._retire_send_session(17, outcome="cancelled")
    assert getter(req) is None and not req.py_kv_send_session_retired
    session.resources_drained.return_value = True
    owner._retire_send_session(17, outcome="cancelled")
    assert getter(req) == "cancelled"
    assert owner.get_send_terminal_outcomes() == {17: "cancelled"}
    owner.stop_send_terminal_outcome_observation(req)
    assert getter(req) is None
    assert owner.get_send_terminal_outcomes() == {}


def test_v2_failed_close_reports_failure_not_cancellation() -> None:
    """Verify V2 failed-session closure produces the failure terminal
    outcome.
    """
    owner = _v2_owner()
    req = _request()
    getter = getattr(owner, "get_send_terminal_outcome", None)
    assert callable(getter), "failed close has no precise observational outcome"
    session = Mock()
    session._enforce_physical_ownership = False
    owner.start_send_terminal_outcome_observation(req)
    owner._close_failed_sessions({17: session}, {17: req}, [17], mark_retired=True)
    assert req.py_kv_send_session_retired and getter(req) == "failed"


def test_v2_pipeline_retirement_is_visible_before_final_request_registration() -> None:
    owner = _v2_owner()
    req = _request()
    session = Mock(exception=None)
    session._enforce_physical_ownership = False
    owner._send_sessions = {17: session}
    owner._send_reqs = {}
    owner.start_send_terminal_outcome_observation(req)
    owner._retire_send_session(17, outcome="cancelled")
    assert owner.get_send_terminal_outcome(req) == "cancelled"


@pytest.mark.parametrize("first_active", [False, True])
def test_pipelined_send_observes_only_the_first_chunk(
    monkeypatch: pytest.MonkeyPatch, events: list, first_active: bool
) -> None:
    """Opening a profiling window cannot turn a later chunk into a new send."""
    owner = _v2_owner()
    owner._enable_pipelined_transfer = True
    owner._fp4_mla_bridge_enabled = False
    owner._send_sessions, owner._send_reqs = {}, {}
    owner._transfer_worker = Mock()
    session = owner._transfer_worker.create_tx_session.return_value
    session._enforce_physical_ownership = False
    session.exception = None
    owner._build_prefill_extent = Mock(
        return_value=SimpleNamespace(local=SimpleNamespace(is_last=False))
    )
    publisher = Mock()
    monkeypatch.setattr("tensorrt_llm._torch.disaggregation.transceiver.PeerPublish", publisher)
    req = _request()
    req.set_kv_cache_transfer_start = Mock()
    wrapper = _wrap(owner, monkeypatch)
    monkeypatch.setattr(torch.autograd, "_profiler_enabled", lambda: first_active)
    wrapper.respond_and_send_async(req)
    assert len(events) == int(first_active)
    monkeypatch.setattr(torch.autograd, "_profiler_enabled", lambda: True)
    wrapper.respond_and_send_async(req)
    owner._transfer_worker.create_tx_session.assert_called_once_with(req)
    assert publisher.return_value.publish.call_count == 2
    owner._retire_send_session(17, outcome="cancelled")
    owner.check_context_transfer_status = Mock(return_value=CtxTransferStatus([], []))
    wrapper.check_context_transfer_status(0)
    expected = ["trtllm::kv_transfer_submit", "trtllm::kv_transfer_cancelled"]
    assert [name for name, _ in events] == (expected if first_active else [])
    assert not wrapper._records


@pytest.mark.parametrize("first_id", [5, 6])
@pytest.mark.parametrize("pending", [False, True])
@pytest.mark.parametrize(
    "ending", ["complete", "cancel_first", "cancel_sibling", "poll_sibling", "late_window"]
)
def test_sampling_candidates_share_one_receive(
    monkeypatch: pytest.MonkeyPatch, events: list, first_id: int, pending: bool, ending: str
) -> None:
    """One V2 admission keeps the first candidate's metadata through sibling retirement."""
    owner = _v2_owner()
    owner._fp4_mla_bridge_enabled = owner._context_first_ownership = False
    owner._wait_reqs, owner._send_sessions, owner._recv_sessions, owner._recv_reqs = {}, {}, {}, {}
    owner._pending_rank_info_admissions = {} if pending else None
    owner._transfer_worker = Mock()
    session = Mock(timed_out=False, committed_failure=True)
    session.has_transferring_tasks.return_value = False

    def start(req: SimpleNamespace) -> None:
        owner._recv_sessions[17] = session
        owner._recv_reqs[17] = req

    owner._start_async_receive = Mock(side_effect=start)
    first, sibling = _request(first_id), _request(11 - first_id)
    first.py_sequence_group = sibling.py_sequence_group = object()
    first.py_request_id, sibling.py_request_id = first.request_id, sibling.request_id
    first.set_kv_cache_transfer_start, sibling.set_kv_cache_transfer_start = Mock(), Mock()
    wrapper = _wrap(owner, monkeypatch)
    monkeypatch.setattr(torch.autograd, "_profiler_enabled", lambda: ending != "late_window")
    wrapper.request_and_receive_async(first)
    monkeypatch.setattr(torch.autograd, "_profiler_enabled", lambda: True)
    wrapper.request_and_receive_async(sibling)
    first.set_kv_cache_transfer_start.assert_called_once()
    sibling.set_kv_cache_transfer_start.assert_called_once()
    admission = owner._transfer_worker.prepare_rank_info if pending else owner._start_async_receive
    admission.assert_called_once_with(first)
    if ending.startswith("cancel"):
        retiring = first if ending == "cancel_first" else sibling
        assert wrapper.cancel_request(retiring)
        terminal = "cancelled" if pending else "failed"
    else:
        status = GenTransferStatus([17], [], [])
        terminal = "complete"
        if ending == "complete":
            # A late cancellation from a different family must not consume this ID.
            stale = _request(7)
            stale.py_sequence_group = object()
            owner.check_gen_transfer_status = Mock(return_value=GenTransferStatus([], [], [stale]))
            wrapper.check_gen_transfer_status(0)
            assert len(events) == 1
        if ending == "poll_sibling":
            sibling.py_kv_transfer_committed_cause = "timeout"
            status = GenTransferStatus([], [], [sibling])
            terminal = "failed"
        owner.check_gen_transfer_status = Mock(return_value=status)
        wrapper.check_gen_transfer_status(0)
    assert not wrapper._records
    if ending == "late_window":
        assert not events
        return
    assert [name for name, _ in events] == [
        "trtllm::kv_transfer_submit",
        f"trtllm::kv_transfer_{terminal}",
    ]
    assert events[0][1] == events[1][1]
    assert decode_profiler_metadata(events[0][1])[1]["kv.request_id"] == first_id


def test_v2_actual_partial_send_admission_keeps_record_until_safe_retirement(
    monkeypatch: pytest.MonkeyPatch, events: list
) -> None:
    """Verify partial real send admission stays observed until safe
    retirement.
    """
    owner = _v2_owner()
    req = _request()
    req.set_kv_cache_transfer_start = lambda value: None
    session = Mock(exception=None)
    session._enforce_physical_ownership = False
    owner._send_sessions = {}
    owner._send_reqs = {}
    owner._recv_sessions = {}
    owner._enable_pipelined_transfer = False
    owner._fp4_mla_bridge_enabled = False
    owner._transfer_worker = SimpleNamespace(create_tx_session=lambda request: session)
    owner._create_cache_extent = lambda request: SimpleNamespace(
        local=SimpleNamespace(is_last=False)
    )
    error = RuntimeError("publication partially admitted")

    def publish(extent: object) -> None:
        raise error

    monkeypatch.setattr(
        "tensorrt_llm._torch.disaggregation.transceiver.PeerPublish",
        lambda native_session, request: SimpleNamespace(publish=publish),
    )
    wrapper = _wrap(owner, monkeypatch)
    with pytest.raises(RuntimeError) as caught:
        wrapper.respond_and_send_async(req)
    assert caught.value is error and wrapper._records
    assert owner.transfer_resource_ownership(req) is True
    owner._retire_send_session(17, outcome="cancelled")
    monkeypatch.setattr(
        owner,
        "check_context_transfer_status",
        lambda bound, mark_complete=False: CtxTransferStatus([], []),
    )
    wrapper.check_context_transfer_status(0)
    assert events[-1][0] == "trtllm::kv_transfer_cancelled" and not wrapper._records


def test_v2_rejected_receive_admission_cleans_observation(
    monkeypatch: pytest.MonkeyPatch, events: list
) -> None:
    """Verify rejected receive admission removes its observation after safe
    cleanup.
    """
    owner = _v2_owner()
    req = _request()
    req.set_kv_cache_transfer_start = lambda value: None
    owner._send_sessions = {}
    owner._recv_sessions = {}
    owner._fp4_mla_bridge_enabled = False
    error = RuntimeError("destination admission rejected")

    def reject(request: object) -> None:
        raise error

    owner._create_cache_extent = reject
    wrapper = _wrap(owner, monkeypatch)
    with pytest.raises(RuntimeError) as caught:
        wrapper.request_and_receive_async(req)
    assert caught.value is error and not wrapper._records
    assert owner.transfer_resource_ownership(req) is False
    assert events[-1][0] == "trtllm::kv_transfer_failed"


def test_v2_completed_retirement_retains_profiler_outcome_until_observation_stops() -> None:
    """Bridge completed retirement to the profiler's complete event without ending observation."""
    owner = _v2_owner()
    req = _request()
    session = Mock()
    session._enforce_physical_ownership = False
    owner._send_sessions = {17: session}
    owner._send_reqs = {17: req}
    owner.start_send_terminal_outcome_observation(req)

    owner._retire_send_session(17, outcome="completed")

    assert req.py_kv_send_session_retired
    assert not owner._send_sessions and not owner._send_reqs
    assert owner.get_send_terminal_outcome(req) == "complete"
    assert owner.get_send_terminal_outcomes() == {17: "complete"}
    owner.stop_send_terminal_outcome_observation(req)
    assert owner.get_send_terminal_outcome(req) is None
    assert owner.get_send_terminal_outcomes() == {}


def test_v2_no_opt_in_does_not_retain_terminal_outcomes() -> None:
    owner = _v2_owner()
    req = _request()
    session = Mock()
    session._enforce_physical_ownership = False
    owner._send_sessions = {17: session}
    owner._send_reqs = {17: req}
    getter = getattr(owner, "get_send_terminal_outcome", None)
    assert callable(getter), "disabled outcome observation contract missing"
    owner._retire_send_session(17, outcome="completed")
    assert getter(req) is None


def test_unknown_native_admission_does_not_strongly_retain_failed_requests(
    monkeypatch: pytest.MonkeyPatch, events: list
) -> None:
    """Verify uncertain native admission does not keep failed requests alive."""
    backend = object.__new__(BindKvCacheTransceiver)
    backend.impl = Mock()
    error = RuntimeError("native admission is unknown")
    backend.impl.respond_and_send_async.side_effect = error
    backend.kv_transfer_timeout_ms = None
    wrapper = _wrap(backend, monkeypatch)
    req = _request()
    reference = weakref.ref(req)
    with pytest.raises(RuntimeError) as caught:
        wrapper.respond_and_send_async(req)
    assert caught.value is error and wrapper._records
    del caught, error
    backend.impl.reset_mock(side_effect=True)
    gc.collect()
    del req
    gc.collect()
    assert reference() is None
    assert not wrapper._records
    assert len(events) == 1


@pytest.mark.parametrize("outcome", ["complete", "failed"])
@pytest.mark.parametrize("new_request_id", [5, 6])
def test_uncertain_native_generation_cannot_consume_reused_status_id(
    monkeypatch: pytest.MonkeyPatch, events: list, outcome: str, new_request_id: int
) -> None:
    """Verify a reused native status ID cannot settle an uncertain older
    generation.
    """
    backend = object.__new__(BindKvCacheTransceiver)
    backend.impl = Mock()
    backend.kv_transfer_timeout_ms = None
    error = RuntimeError("unknown partial native admission")
    backend.impl.respond_and_send_async.side_effect = error
    wrapper = _wrap(backend, monkeypatch)
    old = _request(5, 17)
    new = _request(new_request_id, 23)
    with pytest.raises(RuntimeError) as caught:
        wrapper.respond_and_send_async(old)
    assert caught.value is error
    backend.impl.respond_and_send_async.side_effect = None
    wrapper.respond_and_send_async(new)
    result = ([new_request_id], []) if outcome == "complete" else ([], [new_request_id])
    backend.impl.check_context_transfer_status.return_value = result
    wrapper.check_context_transfer_status(0)
    assert [name for name, _ in events] == [
        "trtllm::kv_transfer_submit",
        "trtllm::kv_transfer_submit",
        f"trtllm::kv_transfer_{outcome}",
    ]
    fields = [decode_profiler_metadata(payload)[1] for _, payload in events]
    assert [(field["kv.request_id"], field["kv.transfer_id"]) for field in fields] == [
        (5, 17),
        (new_request_id, 23),
        (new_request_id, 23),
    ]
    assert backend.impl.method_calls == [
        ("respond_and_send_async", (old,), {}),
        ("respond_and_send_async", (new,), {}),
        ("check_context_transfer_status", (0, False), {}),
    ]
    # Keep the old object alive: weak-reference expiry cannot hide the collision.
    assert old.request_id == 5
    assert len(wrapper._records) == (0 if new_request_id == 5 else 1)


@pytest.mark.parametrize("outcome", ["complete", "failed"])
def test_uncertain_native_duplicate_cannot_consume_admitted_send_status(
    monkeypatch: pytest.MonkeyPatch, events: list, outcome: str
) -> None:
    """A rejected later request cannot inherit the admitted send's terminal ID."""
    backend = object.__new__(BindKvCacheTransceiver)
    backend.impl = _NativeSendBoundary()
    backend.kv_transfer_timeout_ms = None
    wrapper = _wrap(backend, monkeypatch)
    admitted, duplicate = _request(5, 17), _request(5, 18)
    wrapper.respond_and_send_async(admitted)
    with pytest.raises(RuntimeError, match="already queued"):
        wrapper.respond_and_send_async(duplicate)
    backend.impl.pending.remove(admitted.request_id)
    terminal_ids = backend.impl.completed if outcome == "complete" else backend.impl.failed
    terminal_ids.append(admitted.request_id)

    result = wrapper.check_context_transfer_status(0)
    wrapper.check_context_transfer_status(0)

    assert result == (
        CtxTransferStatus([5], []) if outcome == "complete" else CtxTransferStatus([], [5])
    )
    assert [name for name, _ in events] == [
        "trtllm::kv_transfer_submit",
        "trtllm::kv_transfer_submit",
        f"trtllm::kv_transfer_{outcome}",
    ]
    assert events[-1][1] == events[0][1]
    assert duplicate.request_id == 5
    assert not wrapper._records and not wrapper._records_by_status


def test_uncertain_duplicate_keeps_the_admitted_send_outcome_observer(
    monkeypatch: pytest.MonkeyPatch, events: list
) -> None:
    """Dropping an ambiguous admission must preserve the admitted send's observer."""
    backend = _ScriptedTransceiver()
    backend.status_request_id = lambda req: req.request_id
    backend.owned = None
    wrapper = _wrap(backend, monkeypatch)
    admitted, duplicate = _request(5, 17), _request(5, 18)
    wrapper.respond_and_send_async(admitted)
    backend.submit_error = RuntimeError("unknown duplicate admission")
    with pytest.raises(RuntimeError, match="unknown duplicate admission"):
        wrapper.respond_and_send_async(duplicate)
    assert backend.observed == {id(admitted)}
    backend.send_terminal = "complete"

    wrapper.check_context_transfer_status(0)

    assert [name for name, _ in events] == [
        "trtllm::kv_transfer_submit",
        "trtllm::kv_transfer_submit",
        "trtllm::kv_transfer_complete",
    ]
    assert events[-1][1] == events[0][1]
    assert not backend.observed and not wrapper._records


def test_uncertain_native_send_does_not_shadow_reused_receive_domain(
    monkeypatch: pytest.MonkeyPatch, events: list
) -> None:
    """Verify an uncertain send cannot hide a receive with the same numeric
    alias.
    """
    backend = object.__new__(BindKvCacheTransceiver)
    backend.impl = Mock()
    backend.kv_transfer_timeout_ms = None
    error = RuntimeError("unknown send admission")
    backend.impl.respond_and_send_async.side_effect = error
    wrapper = _wrap(backend, monkeypatch)
    old = _request(5, 17)
    new = _request(5, 23)
    with pytest.raises(RuntimeError) as caught:
        wrapper.respond_and_send_async(old)
    assert caught.value is error
    wrapper.request_and_receive_async(new)
    new.state = LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE
    backend.impl.check_gen_transfer_status.return_value = None
    wrapper.check_gen_transfer_status(0)
    assert [name for name, _ in events] == [
        "trtllm::kv_transfer_submit",
        "trtllm::kv_transfer_submit",
        "trtllm::kv_transfer_complete",
    ]
    assert decode_profiler_metadata(events[-1][1])[1]["kv.direction"] == "recv"
    assert len(wrapper._records) == 1 and old.request_id == 5


def test_profile_metadata_failure_never_skips_transfer_or_replaces_error(
    monkeypatch: pytest.MonkeyPatch, events: list
) -> None:
    """Verify metadata failure preserves admission and the original backend
    error.
    """
    backend = _ScriptedTransceiver()
    wrapper = _wrap(backend, monkeypatch)
    req = _request()
    del req.prompt_len
    error = RuntimeError("backend admission")
    backend.submit_error = error
    with pytest.raises(RuntimeError) as caught:
        wrapper.respond_and_send_async(req)
    assert caught.value is error and backend.call_log == ["send"]
    assert not wrapper._records


def test_reused_request_after_terminal_gets_a_fresh_observation(
    monkeypatch: pytest.MonkeyPatch, events: list
) -> None:
    """Verify a reused request receives a new observation after terminal
    cleanup.
    """
    backend = _ScriptedTransceiver()
    wrapper = _wrap(backend, monkeypatch)
    req = _request()
    wrapper.respond_and_send_async(req)
    backend.send_terminal = "complete"
    wrapper.check_context_transfer_status(0)
    backend.send_terminal = None
    req.prompt_len = 256
    wrapper.respond_and_send_async(req)
    backend.send_terminal = "failed"
    wrapper.check_context_transfer_status(0)
    assert [name for name, _ in events] == [
        "trtllm::kv_transfer_submit",
        "trtllm::kv_transfer_complete",
        "trtllm::kv_transfer_submit",
        "trtllm::kv_transfer_failed",
    ]
    assert decode_profiler_metadata(events[2][1])[1]["kv.prompt_tokens"] == 256


def test_receive_terminal_state_does_not_override_live_resource_owner(
    monkeypatch: pytest.MonkeyPatch, events: list
) -> None:
    """Verify terminal request state cannot settle a still-owned receive
    session.
    """
    backend = _ScriptedTransceiver()
    backend.owned = True
    wrapper = _wrap(backend, monkeypatch)
    req = _request()
    wrapper.request_and_receive_async(req)
    req.state = LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE
    backend.check_gen_transfer_status = lambda bound: GenTransferStatus([], [], [])
    wrapper.check_gen_transfer_status(0)
    assert len(events) == 1 and wrapper._records
    backend.owned = False
    wrapper.check_gen_transfer_status(0)
    assert events[-1][0] == "trtllm::kv_transfer_complete" and not wrapper._records


@pytest.mark.parametrize("bound", [None, 0, 2])
def test_receive_status_arguments_and_result_identity_are_unchanged(
    monkeypatch: pytest.MonkeyPatch, bound: int | None
) -> None:
    backend = _ScriptedTransceiver()
    result = GenTransferStatus([], [], [])
    calls: list[int | None] = []

    def status(value: int | None) -> GenTransferStatus:
        calls.append(value)
        return result

    backend.check_gen_transfer_status = status
    wrapper = _wrap(backend, monkeypatch)
    assert wrapper.check_gen_transfer_status(bound) is result
    assert calls == [bound]


def test_unknown_admission_cannot_reuse_a_stale_terminal_request_state(
    monkeypatch: pytest.MonkeyPatch, events: list
) -> None:
    """Verify stale terminal state cannot settle uncertain new admission."""
    backend = object.__new__(BindKvCacheTransceiver)
    backend.impl = Mock()
    backend.impl.respond_and_send_async.side_effect = RuntimeError("unknown admission")
    backend.impl.check_gen_transfer_status.return_value = None
    backend.kv_transfer_timeout_ms = None
    wrapper = _wrap(backend, monkeypatch)
    req = _request()
    req.state = LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE
    backend.impl.request_and_receive_async.side_effect = RuntimeError("unknown admission")
    with pytest.raises(RuntimeError):
        wrapper.request_and_receive_async(req)
    wrapper.check_gen_transfer_status(0)
    assert wrapper._records and len(events) == 1


@pytest.mark.parametrize("terminal", ["complete", "failed", "sync-complete"])
def test_successful_native_receive_retry_confirms_admission(
    monkeypatch: pytest.MonkeyPatch, events: list, terminal: str
) -> None:
    """A retry of the same request becomes an ordinary successful observation."""
    backend = object.__new__(BindKvCacheTransceiver)
    backend.impl = Mock()
    backend.kv_transfer_timeout_ms = None
    backend.impl.check_gen_transfer_status.return_value = None
    error = RuntimeError("unknown receive admission")
    backend.impl.request_and_receive_async.side_effect = error
    wrapper = _wrap(backend, monkeypatch)
    req = _request()
    req.state = LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE
    with pytest.raises(RuntimeError) as caught:
        wrapper.request_and_receive_async(req)
    assert caught.value is error
    record = next(iter(wrapper._records.values()))
    assert record.admission_uncertain
    assert isinstance(record.request, weakref.ReferenceType)
    wrapper.check_gen_transfer_status(0)
    assert len(events) == 1 and wrapper._records

    backend.impl.cancel_request.return_value = False
    backend._supports_inflight_request_cancellation = True
    assert wrapper.cancel_request(req) is False
    backend.impl.request_and_receive_async.side_effect = None
    if terminal == "sync-complete":
        wrapper.request_and_receive_sync(req)
    else:

        def admitted(request: SimpleNamespace) -> None:
            request.state = (
                LlmRequestState.DISAGG_TRANS_ERROR
                if terminal == "failed"
                else LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS
            )

        backend.impl.request_and_receive_async.side_effect = admitted
        wrapper.request_and_receive_async(req)
        assert not record.admission_uncertain and record.request is req
        if terminal == "complete":
            assert len(events) == 1
            wrapper.check_gen_transfer_status(0)
            assert len(events) == 1
            req.state = LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE
            wrapper.check_gen_transfer_status(0)
    assert [name for name, _ in events] == [
        "trtllm::kv_transfer_submit",
        "trtllm::kv_transfer_failed" if terminal == "failed" else "trtllm::kv_transfer_complete",
    ]
    assert not wrapper._records and not wrapper._records_by_status
    assert not wrapper._receive_state_records
    assert events[0][1] == events[1][1]


def test_failed_native_receive_retry_keeps_uncertainty_and_original_error(
    monkeypatch: pytest.MonkeyPatch, events: list
) -> None:
    """A second unknown admission keeps its weak observation and exact exception."""
    backend = object.__new__(BindKvCacheTransceiver)
    backend.impl = Mock()
    backend.kv_transfer_timeout_ms = None
    backend.impl.check_gen_transfer_status.return_value = None
    wrapper = _wrap(backend, monkeypatch)
    req = _request()
    req.state = LlmRequestState.DISAGG_GENERATION_TRANS_COMPLETE
    errors = [RuntimeError("first admission"), RuntimeError("retry admission")]
    for error in errors:
        backend.impl.request_and_receive_async.side_effect = error
        with pytest.raises(RuntimeError) as caught:
            wrapper.request_and_receive_async(req)
        assert caught.value is error
    record = next(iter(wrapper._records.values()))
    assert record.admission_uncertain and isinstance(record.request, weakref.ReferenceType)
    wrapper.check_gen_transfer_status(0)
    assert len(events) == 1 and wrapper._records
    assert backend.impl.request_and_receive_async.call_count == 2


def test_transceiver_selects_its_status_id_domain(monkeypatch, events) -> None:
    """Correlate an unfamiliar runtime using its own local status ID rule."""
    backend = _ScriptedTransceiver()
    backend.status_request_id = lambda req: 901
    backend.check_context_transfer_status = lambda bound, mark_complete=False: CtxTransferStatus(
        [901], []
    )
    wrapper = _wrap(backend, monkeypatch)
    wrapper.respond_and_send_async(_request())
    wrapper.check_context_transfer_status(0)
    assert [name for name, _ in events] == [
        "trtllm::kv_transfer_submit",
        "trtllm::kv_transfer_complete",
    ]
    assert decode_profiler_metadata(events[0][1])[1]["kv.aliases"]["status"] == 901
    assert not wrapper._records and not backend.observed


def test_discard_race_cannot_remove_replacement_observation(monkeypatch, events) -> None:
    """An expiring observation cannot erase a new generation of its identity key."""
    backend = _ScriptedTransceiver()
    wrapper = _wrap(backend, monkeypatch)
    req = _request()
    wrapper.respond_and_send_async(req)
    old = next(iter(wrapper._records.values()))
    entered, replaced = Event(), Event()
    acquisition_attempted, replacement_blocked = Event(), Event()
    first_thread = replacement_thread = None
    records_lock = wrapper._records_lock

    class ObservedLock:
        def __enter__(self) -> "ObservedLock":
            acquired = records_lock.acquire(blocking=False)
            if current_thread() is replacement_thread and not acquisition_attempted.is_set():
                if not acquired:
                    replacement_blocked.set()
                acquisition_attempted.set()
            if not acquired:
                records_lock.acquire()
            return self

        def __exit__(self, _exc_type: object, _exc_value: object, _traceback: object) -> None:
            records_lock.release()

    class PausedLookup(dict):
        def get(self, key, default=None):
            value = super().get(key, default)
            if current_thread() is first_thread and not entered.is_set():
                entered.set()
                assert acquisition_attempted.wait(timeout=5)
                if not replacement_blocked.is_set():
                    assert replaced.wait(timeout=5)
            return value

    wrapper._records_lock = ObservedLock()
    wrapper._records = PausedLookup(wrapper._records)

    def expire() -> None:
        nonlocal first_thread
        first_thread = current_thread()
        wrapper._discard(old)

    def replace():
        nonlocal replacement_thread
        replacement_thread = current_thread()
        assert entered.wait(timeout=5)
        wrapper._discard(old)
        fresh = wrapper._register(req, "send")
        replaced.set()
        return fresh

    with ThreadPoolExecutor(max_workers=2) as pool:
        expired = pool.submit(expire)
        replacement = pool.submit(replace)
        expired.result(timeout=10)
        fresh = replacement.result(timeout=10)
    assert wrapper._records == {fresh.key: fresh}
    assert wrapper._records_by_status == {("send", 17): {fresh.key: fresh}}
    assert id(req) in backend.observed
    backend.send_terminal = "complete"
    wrapper.check_context_transfer_status(0)
    assert events[-1][0] == "trtllm::kv_transfer_complete"
    assert not wrapper._records and not backend.observed


def test_v2_send_outcome_observation_starts_and_stops_explicitly() -> None:
    """Stopping observation drops only the tracked send's retired outcome."""
    owner = _v2_owner()
    first, second = _request(), _request(6, 18)
    owner.start_send_terminal_outcome_observation(first)
    owner.start_send_terminal_outcome_observation(second)
    owner._record_send_terminal_outcome(17, "complete")
    owner._record_send_terminal_outcome(18, "failed")
    owner.stop_send_terminal_outcome_observation(first)
    assert owner.get_send_terminal_outcomes() == {18: "failed"}
    assert owner.get_send_terminal_outcome(first) is None
    assert owner.get_send_terminal_outcome(second) == "failed"


@pytest.mark.parametrize(
    "disagg_id,ctx_id,want", [(17, 23, 17), (None, 23, 23), (None, None, 5), (0, 23, 0)]
)
def test_profile_transfer_id_matches_native_session_wire_id(
    monkeypatch, events, disagg_id, ctx_id, want
) -> None:
    """The trace and both session roles resolve the same peer-visible ID."""
    from tensorrt_llm._torch.disaggregation.native.transfer import RxSession, TxSession

    req = _request(5, disagg_id, ctx_id)
    wrapper = _wrap(FakeKvCacheTransceiver(), monkeypatch)
    wrapper.respond_and_send_async(req)
    for cls in (TxSession, RxSession):
        session = SimpleNamespace(
            _base_args=SimpleNamespace(params=req.py_disaggregated_params), request_id=5
        )
        assert cls.disagg_request_id.fget(session) == want
    assert decode_profiler_metadata(events[0][1])[1]["kv.transfer_id"] == want
