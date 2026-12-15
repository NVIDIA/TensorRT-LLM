# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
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
"""Bounded polling tests for KvCacheTransceiverV2 Tx sessions."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from types import MethodType, SimpleNamespace
from typing import Optional
from unittest.mock import Mock

import pytest
from test_common.host_cache_manager import make_host_cache_manager
from test_common.llm_request_stubs import make_llm_request_stub

import tensorrt_llm._torch.disaggregation.native.transfer as transfer_mod
import tensorrt_llm._torch.disaggregation.transceiver as transceiver_mod
from tensorrt_llm._torch.disaggregation.base import TokenRange
from tensorrt_llm._torch.disaggregation.base.transfer import SessionStatus, WaitResult
from tensorrt_llm._torch.disaggregation.kv_cache_transceiver import (
    CtxTransferStatus,
    GenTransferStatus,
)
from tensorrt_llm._torch.disaggregation.native.extent import Chunk
from tensorrt_llm._torch.disaggregation.native.transfer import (
    AgentResult,
    KVRecvTask,
    Receiver,
    RxSession,
    TaskStatus,
    TransferWorker,
    TransferWorkerConfig,
    TxSession,
    _LogicalOutcomes,
)
from tensorrt_llm._torch.disaggregation.transceiver import KvCacheTransceiverV2
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest
from tensorrt_llm.bindings import LlmRequestState, SamplingConfig
from tensorrt_llm.disaggregated_params import DisaggregatedParams
from tensorrt_llm.llmapi.llm_args import CacheTransceiverConfig
from tensorrt_llm.mapping import Mapping

pytestmark = pytest.mark.cpu_only


@dataclass
class _FakeRequest:
    state: Optional[LlmRequestState] = None
    py_kv_send_session_retired: bool = False


class _FakeTransferWorker:
    def __init__(self) -> None:
        self.sweep_count = 0

    def sweep_stale_req_infos(self) -> None:
        self.sweep_count += 1


class _FakeSession:
    def __init__(
        self,
        rid: int,
        wait_result: Optional[WaitResult],
        *,
        status: SessionStatus = SessionStatus.READY,
        is_completed: bool = False,
        has_failed: bool = False,
        has_transferring_tasks: bool = False,
    ) -> None:
        self._rid = rid
        self._wait_result = wait_result
        self._status = status
        self._is_completed = is_completed
        self._has_failed = has_failed
        self._has_transferring_tasks = has_transferring_tasks
        self.blocking_calls: list[bool] = []
        self.closed = False
        self.aux_slot: Optional[int] = 0

    @property
    def disagg_request_id(self) -> int:
        return self._rid

    @property
    def status(self) -> SessionStatus:
        return self._status

    def wait_complete(self, blocking: bool = True) -> Optional[WaitResult]:
        self.blocking_calls.append(blocking)
        return self._wait_result

    def is_completed(self) -> bool:
        return self._is_completed

    def has_failed(self) -> bool:
        return self._has_failed

    def has_transferring_tasks(self) -> bool:
        return self._has_transferring_tasks

    def close(self) -> None:
        self.closed = True
        self.aux_slot = None


class _FakeTask:
    def __init__(
        self,
        status: TaskStatus,
        wait_result: bool | list[bool] = True,
        on_wait: Optional[Callable[[Optional[float]], None]] = None,
    ) -> None:
        self.status = status
        self._wait_results = list(wait_result) if isinstance(wait_result, list) else [wait_result]
        self._on_wait = on_wait
        self.wait_calls: list[Optional[float]] = []

    def wait(self, timeout: Optional[float] = None) -> bool:
        self.wait_calls.append(timeout)
        if self._on_wait is not None:
            self._on_wait(timeout)
        result = self._wait_results.pop(0) if len(self._wait_results) > 1 else self._wait_results[0]
        if result and self.status != TaskStatus.ERROR:
            self.status = TaskStatus.TRANSFERRED
        return result


class _FakeClock:
    def __init__(self, now_s: float = 0.0) -> None:
        self.now_s = now_s

    def monotonic(self) -> float:
        return self.now_s

    def advance(self, elapsed_s: Optional[float]) -> None:
        assert elapsed_s is not None
        self.now_s += elapsed_s


def _make_transceiver(
    sessions: dict[int, _FakeSession],
    reqs: Optional[dict[int, _FakeRequest]] = None,
) -> KvCacheTransceiverV2:
    transceiver = object.__new__(KvCacheTransceiverV2)
    transceiver._send_sessions = sessions
    transceiver._send_reqs = reqs or {rid: _FakeRequest() for rid in sessions}
    transceiver._sender_future_timeout_ms = 123
    transceiver.kv_transfer_timeout_ms = 60_000
    # Attributes read by check_context_transfer_status before it processes sessions.
    transceiver._ever_had_send_session = True
    transceiver._ctx_need_tp_sync = False
    transceiver._ctx_need_pp_sync = False
    transceiver._transfer_worker = _FakeTransferWorker()
    transceiver._ctx_consensus = lambda local_ids: list(local_ids)
    transceiver._ctx_consensus_outcome = (
        lambda _to_process, cancelled, failed, completed, quiesced: (
            cancelled,
            failed,
            completed,
            quiesced,
            set(),
        )
    )
    return transceiver


def _make_tx_session(
    kv_tasks: list[_FakeTask],
    *,
    need_aux: bool = False,
    aux_task: Optional[_FakeTask] = None,
    timeout_s: Optional[float] = 0.25,
    deadline_monotonic_s: Optional[float] = None,
) -> TxSession:
    session = object.__new__(TxSession)
    session._logical_outcomes = _LogicalOutcomes()
    session._timeout_s = timeout_s
    session._overall_timeout_s = None
    session._deadline_monotonic_s = deadline_monotonic_s
    session._need_aux = need_aux
    session._terminal_status = None
    session._exception = None
    session.receiver_ready = True
    session.kv_tasks = kv_tasks
    session.aux_task = aux_task
    session._has_last_slice = True
    session.lock = threading.Lock()
    session._closed = False
    session._aux_buffer = None
    session.aux_slot = None
    session._sender = None
    return session


def _assert_context_timeout_retains_transfer(
    transceiver: KvCacheTransceiverV2,
    session: _FakeSession | TxSession,
    req: _FakeRequest,
    warning: Mock,
    unavailable_reason: str,
) -> None:
    assert transceiver._send_sessions == {16: session}
    assert transceiver._send_reqs == {16: req}
    assert session.aux_slot == 0
    assert req.state is None
    assert not req.py_kv_send_session_retired
    messages = [
        args[0] for args, _kwargs in warning.call_args_list if args[0].startswith("TxSession ")
    ]
    assert len(messages) == 2
    for message in messages:
        assert "rid=16" in message
        assert "kv_transfer_timeout_ms=60000ms" in message
        assert "keeping it in progress" in message
        assert "deadline_owner=native_sender_overall_wait" in message
        assert f"progress_at_observation=unavailable({unavailable_reason})" in message


def test_context_transfer_status_bounded_poll_keeps_not_ready_session_queued(
    monkeypatch,
) -> None:
    session = _FakeSession(rid=11, wait_result=None)
    transceiver = _make_transceiver({11: session})
    monotonic = Mock(side_effect=[0.0, 0.0, 0.123])
    monkeypatch.setattr(
        "tensorrt_llm._torch.disaggregation.transceiver.time.monotonic",
        monotonic,
    )
    monkeypatch.setattr(
        "tensorrt_llm._torch.disaggregation.transceiver.time.sleep",
        Mock(),
    )

    status = transceiver.check_context_transfer_status(at_least_request_num=1)
    assert isinstance(status, CtxTransferStatus)
    completed, failed = status

    assert completed == []
    assert failed == []
    assert session.blocking_calls == [False]
    assert not session.closed
    assert 11 in transceiver._send_sessions
    assert 11 in transceiver._send_reqs
    assert isinstance(transceiver._transfer_worker, _FakeTransferWorker)
    assert transceiver._transfer_worker.sweep_count == 1


def test_context_transfer_status_bounded_poll_reaps_completion(monkeypatch) -> None:
    session = _FakeSession(rid=14, wait_result=WaitResult.COMPLETED)
    req = _FakeRequest()
    transceiver = _make_transceiver({14: session}, {14: req})

    def complete_on_poll(blocking: bool = True) -> WaitResult:
        session.blocking_calls.append(blocking)
        session._is_completed = True
        return WaitResult.COMPLETED

    session.wait_complete = complete_on_poll
    sleep = Mock()
    monkeypatch.setattr(
        "tensorrt_llm._torch.disaggregation.transceiver.time.monotonic",
        Mock(return_value=0.0),
    )
    monkeypatch.setattr(
        "tensorrt_llm._torch.disaggregation.transceiver.time.sleep",
        sleep,
    )

    completed, failed = transceiver.check_context_transfer_status(at_least_request_num=1)

    assert completed == [14]
    assert failed == []
    assert session.blocking_calls == [False, False]
    sleep.assert_called_once_with(0.001)
    assert session.closed
    assert 14 not in transceiver._send_sessions
    assert 14 not in transceiver._send_reqs


def test_context_transfer_status_block_all_uses_blocking_wait() -> None:
    session = _FakeSession(rid=12, wait_result=WaitResult.COMPLETED)
    req = _FakeRequest()
    transceiver = _make_transceiver({12: session}, {12: req})

    completed, failed = transceiver.check_context_transfer_status(
        at_least_request_num=None,
        mark_complete=True,
    )

    assert completed == [12]
    assert failed == []
    assert session.blocking_calls == [True]
    assert session.closed
    assert req.state == LlmRequestState.DISAGG_CONTEXT_COMPLETE
    assert 12 not in transceiver._send_sessions
    assert 12 not in transceiver._send_reqs


def test_context_transfer_status_timeout_retains_session_and_request(monkeypatch) -> None:
    session = _FakeSession(rid=16, wait_result=WaitResult.TIMEOUT)
    req = _FakeRequest()
    transceiver = _make_transceiver({16: session}, {16: req})
    transceiver.kv_transfer_timeout_ms = 60_000
    warning = Mock()
    monkeypatch.setattr(
        "tensorrt_llm._torch.disaggregation.transceiver.logger.warning",
        warning,
    )

    for _ in range(2):
        completed, failed = transceiver.check_context_transfer_status(None)
        assert completed == []
        assert failed == []

    assert session.blocking_calls == [True, True]
    assert not session.closed
    _assert_context_timeout_retains_transfer(
        transceiver, session, req, warning, "alternate_session"
    )


@pytest.mark.parametrize("context", [False, True])
def test_timeout_description_selects_local_session_without_polling(context: bool) -> None:
    """Executor timeout attribution uses native session data only when available."""
    session = (
        _make_tx_session([])
        if context
        else RxSession(
            request_id=16,
            params=DisaggregatedParams(disagg_request_id=16),
            receiver=SimpleNamespace(
                _enforce_physical_ownership=False,
                setup_session=Mock(),
                clear_session=Mock(),
            ),
            prompt_embeds_digest=None,
        )
    )
    progress = f"progress_at_observation={'tx' if context else 'rx'}"
    session._timeout_progress_description = Mock(return_value=progress)
    session.wait_complete = Mock(side_effect=AssertionError("timeout description must not poll"))
    transceiver = _make_transceiver({16: session} if context else {})
    transceiver._recv_sessions = {} if context else {16: session}
    req = make_llm_request_stub(
        py_request_id=16,
        request_id=16,
        py_disaggregated_params=None,
        is_context_only_request=context,
    )
    assert transceiver._describe_transfer_timeout(req) == progress
    session._timeout_progress_description.assert_called_once_with()
    transceiver._send_sessions.clear()
    transceiver._recv_sessions.clear()
    assert "unavailable(session_not_found)" in transceiver._describe_transfer_timeout(req)
    session.wait_complete.assert_not_called()
    assert session.close()


def test_context_timeout_snapshot_failure_does_not_release_session(monkeypatch) -> None:
    session = _make_tx_session([_FakeTask(TaskStatus.TRANSFERRING)])
    session._base_args = SimpleNamespace(params=SimpleNamespace(disagg_request_id=16))
    session._aux_buffer = Mock()
    session.aux_slot = 0
    session.wait_complete = Mock(return_value=WaitResult.TIMEOUT)
    session._timeout_progress_description = Mock(side_effect=RuntimeError("snapshot unavailable"))
    req = _FakeRequest()
    transceiver = _make_transceiver({16: session}, {16: req})
    warning = Mock()
    monkeypatch.setattr("tensorrt_llm._torch.disaggregation.transceiver.logger.warning", warning)

    for _ in range(2):
        completed, failed = transceiver.check_context_transfer_status(None)
        assert completed == []
        assert failed == []

    assert not session._closed
    session._aux_buffer.free_slot.assert_not_called()
    assert session.wait_complete.call_count == 2
    assert session._timeout_progress_description.call_count == 2
    _assert_context_timeout_retains_transfer(transceiver, session, req, warning, "snapshot_failed")
    assert session.close()


def test_context_transfer_status_zero_budget_processes_task_level_failure() -> None:
    session = _FakeSession(
        rid=13,
        wait_result=WaitResult.FAILED,
        has_failed=True,
    )
    req = _FakeRequest()
    transceiver = _make_transceiver({13: session}, {13: req})

    completed, failed = transceiver.check_context_transfer_status(at_least_request_num=0)

    assert completed == []
    assert failed == [13]
    assert session.blocking_calls == [False]
    assert session.closed
    assert req.state is None
    assert req.py_kv_send_session_retired
    assert 13 not in transceiver._send_sessions
    assert 13 not in transceiver._send_reqs


@pytest.mark.parametrize(
    ("status", "has_failed"),
    [
        (SessionStatus.CANCELLED, True),
        (SessionStatus.ERROR, True),
    ],
)
def test_context_transfer_status_retains_terminal_session_during_write(
    status: SessionStatus,
    has_failed: bool,
) -> None:
    session = _FakeSession(
        rid=17,
        wait_result=WaitResult.FAILED,
        status=status,
        has_failed=has_failed,
        has_transferring_tasks=True,
    )
    req = _FakeRequest()
    transceiver = _make_transceiver({17: session}, {17: req})

    completed, failed = transceiver.check_context_transfer_status(at_least_request_num=0)

    assert completed == []
    assert failed == []
    assert not session.closed
    assert transceiver._send_sessions == {17: session}
    assert transceiver._send_reqs == {17: req}
    assert req.state is None


def test_context_transfer_status_retires_quiesced_cancelled_session() -> None:
    session = _FakeSession(
        rid=18,
        wait_result=WaitResult.FAILED,
        status=SessionStatus.CANCELLED,
        has_failed=True,
    )
    req = _FakeRequest()
    transceiver = _make_transceiver({18: session}, {18: req})

    status = transceiver.check_context_transfer_status(at_least_request_num=0)
    completed, failed = status
    assert status.cancelled_request_ids == (18,)

    assert completed == []
    assert failed == []
    assert session.closed
    assert 18 not in transceiver._send_sessions
    assert 18 not in transceiver._send_reqs


def test_context_transfer_status_skips_consensus_when_never_sent() -> None:
    # A worker that never sends skips the ctx consensus even when TP sync would need it, but still
    # sweeps so nothing leaks.
    transceiver = object.__new__(KvCacheTransceiverV2)
    transceiver._ever_had_send_session = False
    transceiver._ctx_need_tp_sync = True
    transceiver._ctx_need_pp_sync = False
    transceiver._send_sessions = {}
    transceiver._send_reqs = {}
    transceiver._transfer_worker = _FakeTransferWorker()
    transceiver._ctx_consensus = Mock(side_effect=AssertionError("consensus must be skipped"))

    completed, failed = transceiver.check_context_transfer_status(at_least_request_num=0)

    assert completed == []
    assert failed == []
    transceiver._ctx_consensus.assert_not_called()
    assert isinstance(transceiver._transfer_worker, _FakeTransferWorker)
    assert transceiver._transfer_worker.sweep_count == 1


def test_context_transfer_status_never_sent_no_sync_is_a_noop() -> None:
    # With no tp/pp sync (e.g. attention_dp), a never-sent worker skips the consensus and the sweep,
    # unchanged from before -- a true no-op, so the fix can't slow attention_dp workers.
    transceiver = object.__new__(KvCacheTransceiverV2)
    transceiver._ever_had_send_session = False
    transceiver._ctx_need_tp_sync = False
    transceiver._ctx_need_pp_sync = False
    transceiver._send_sessions = {}
    transceiver._send_reqs = {}
    transceiver._transfer_worker = _FakeTransferWorker()
    transceiver._ctx_consensus = Mock(side_effect=AssertionError("consensus must be skipped"))

    assert transceiver.check_context_transfer_status(at_least_request_num=0) == ([], [])
    transceiver._ctx_consensus.assert_not_called()
    assert isinstance(transceiver._transfer_worker, _FakeTransferWorker)
    assert transceiver._transfer_worker.sweep_count == 0  # matches the original early-out exactly


def test_gen_transfer_status_enters_consensus_when_sync_required() -> None:
    transceiver = object.__new__(KvCacheTransceiverV2)
    transceiver._init_receive_cancellation_state()
    transceiver._ever_had_recv_session = False
    transceiver._gen_need_sync = True
    transceiver._init_gen_idle_poll(False)
    transceiver._recv_sessions = {}
    transceiver._recv_reqs = {}
    transceiver._gen_consensus = Mock(return_value=[])
    transceiver._build_to_process = Mock(return_value=[])
    transceiver._gen_consensus_outcome = Mock(return_value=([], [], [], set(), set()))
    transceiver._close_failed_sessions = Mock()

    status = transceiver.check_gen_transfer_status(at_least_request_num=0)
    assert isinstance(status, GenTransferStatus)
    completed, failed, cancelled = status

    assert completed == []
    assert failed == []
    assert cancelled == []
    transceiver._gen_consensus.assert_called_once_with([])
    # to_process, cancelled, failed, completed, locally_verified
    transceiver._gen_consensus_outcome.assert_called_once_with([], [], [], [], [])


def test_consensus_outcome_uses_single_batched_allgather() -> None:
    # The outcome and quiescence id lists are exchanged with ONE allgather.
    transceiver = object.__new__(KvCacheTransceiverV2)
    calls: list = []

    def fake_allgather(payload):
        calls.append(payload)
        # rank0 = this rank; rank1 = a peer rank.
        return [payload, [[], [99], [7, 8], [7, 99]]]

    to_process = [1, 2, 7, 8, 99]
    new_cancelled, new_failed, new_completed, new_quiesced = transceiver._consensus_outcome(
        to_process, [1], [2], [7], fake_allgather, True, [1, 7]
    )

    assert len(calls) == 1  # batched: a single allgather, not three
    assert calls[0] == [[1], [2], [7], [1, 7]]
    assert new_cancelled == [1]  # union of cancelled across ranks
    assert new_failed == [2, 99]  # union of failed across ranks
    assert new_completed == [7]  # intersection only (8 is completed on the peer only)
    assert new_quiesced == [7]


@pytest.mark.parametrize("peer_failed", [False, True])
def test_ctx_tp_consensus_does_not_complete_when_peer_times_out(peer_failed) -> None:
    transceiver = object.__new__(KvCacheTransceiverV2)
    req = SimpleNamespace(py_kv_transfer_timed_out=False, py_kv_transfer_committed_cause=None)
    transceiver._send_sessions = {}
    transceiver._send_reqs = {21: req}
    transceiver._ctx_need_tp_sync = True
    transceiver._ctx_need_pp_sync = False
    transceiver._dist = SimpleNamespace(
        tp_allgather=lambda payload: [
            payload,
            [[], [21], [], [21], [21]] if peer_failed else [[], [], [], [], [21]],
        ],
    )

    cancelled, failed, completed, quiesced, _ = transceiver._ctx_consensus_outcome(
        [21], [], [], [21], [21]
    )

    assert cancelled == []
    assert failed == ([21] if peer_failed else [])
    # The agreed timeout is accounting only; this rank's deadline did not expire.
    assert req.py_kv_transfer_committed_cause == ("timeout" if peer_failed else None)
    assert req.py_kv_transfer_timed_out is False
    assert completed == []
    assert quiesced == ([21] if peer_failed else [])


@pytest.mark.parametrize("observed_here", [True, False], ids=["observed-here", "observed-on-peer"])
def test_ctx_tp_vote_spreads_an_executor_observed_deadline(observed_here) -> None:
    """A completed send counts the deadline one rank's executor observed on every rank."""
    sent = []
    req = SimpleNamespace(
        py_kv_transfer_timed_out=observed_here, py_kv_transfer_committed_cause=None
    )
    transceiver = object.__new__(KvCacheTransceiverV2)
    transceiver._send_sessions = {21: SimpleNamespace(timed_out=False)}
    transceiver._send_reqs = {21: req}
    transceiver._ctx_need_tp_sync = True
    transceiver._ctx_need_pp_sync = False

    def tp_allgather(payload):
        sent.append(payload)
        # Both writers finished; only one rank's executor saw the deadline expire.
        return [payload, [[], [], [21], [21], [] if observed_here else [21]]]

    transceiver._dist = SimpleNamespace(tp_allgather=tp_allgather)

    cancelled, failed, completed, quiesced, backend_failed = transceiver._ctx_consensus_outcome(
        [21], [], [], [21], [21]
    )

    assert sent == [[[], [], [21], [21], [21] if observed_here else []]]
    assert (cancelled, failed, completed, quiesced) == ([], [], [21], [21])
    assert backend_failed == set()
    # Every rank counts the agreed timeout; only the observing rank keeps the
    # executor flag that arms its timeout cleanup.
    assert req.py_kv_transfer_committed_cause == "timeout"
    assert req.py_kv_transfer_timed_out is observed_here


@pytest.mark.parametrize("local_failure", [False, True])
def test_ctx_consensus_keeps_failure_evidence_with_cancel(local_failure) -> None:
    transceiver = object.__new__(KvCacheTransceiverV2)
    transceiver._send_sessions = {}
    transceiver._send_reqs = {}
    transceiver._ctx_need_tp_sync = True
    transceiver._ctx_need_pp_sync = False
    transceiver._dist = SimpleNamespace(
        tp_allgather=lambda payload: [payload, [[21], [], [], [21], []]],
    )

    cancelled, failed, completed, quiesced, backend_failed = transceiver._ctx_consensus_outcome(
        [21], [], [21] if local_failure else [], [] if local_failure else [21], [21]
    )

    assert (cancelled, failed, completed, quiesced) == ([21], [], [], [21])
    assert backend_failed == ({21} if local_failure else set())


def test_ctx_pp_consensus_does_not_complete_when_peer_times_out() -> None:
    transceiver = object.__new__(KvCacheTransceiverV2)
    transceiver._send_sessions = {}
    transceiver._send_reqs = {}
    transceiver._ctx_need_tp_sync = False
    transceiver._ctx_need_pp_sync = True
    transceiver._dist = SimpleNamespace(
        tp_allgather=Mock(side_effect=AssertionError("TP allgather must be skipped")),
        pp_allgather=lambda payload: [payload, [[], [], [], [], []]],
    )

    cancelled, failed, completed, quiesced, _ = transceiver._ctx_consensus_outcome(
        [22], [], [], [22], [22]
    )

    assert cancelled == []
    assert failed == []
    assert completed == []
    assert quiesced == []
    transceiver._dist.tp_allgather.assert_not_called()


@pytest.mark.skip(
    reason="ctx idle fast-path was dropped from this branch. TODO: when the "
    "fast-path is reintroduced, its terminal-count reduction must mirror "
    "_ctx_consensus()'s communicator scope (TP group, then PP group; TP "
    "skipped under attention DP) — a WORLD-scoped allreduce hangs under "
    "ADP+PP because independent attention-DP lanes poll on their own "
    "schedules. Re-enable this test and add scoped mock coverage for the "
    "TP+PP and ADP+PP configurations plus real-collective MP tests."
)
def test_ctx_consensus_fastpath_skips_when_idle(monkeypatch) -> None:
    # With the fast-path enabled, an all-zero terminal count (one fixed-size
    # allreduce) makes every rank skip the variable-length consensus; a non-zero
    # count falls through to the normal consensus path.
    monkeypatch.setattr(
        "tensorrt_llm._torch.disaggregation.transceiver._CTX_CONSENSUS_FASTPATH", True
    )
    transceiver = object.__new__(KvCacheTransceiverV2)
    transceiver._ever_had_send_session = True
    transceiver._ctx_need_tp_sync = True
    transceiver._ctx_need_pp_sync = False
    transceiver._send_sessions = {}
    transceiver._send_reqs = {}
    transceiver._dist = Mock()
    transceiver._dist.allreduce = Mock(return_value=0)
    transceiver._ctx_consensus = Mock(return_value=[])
    transceiver._build_to_process = Mock(return_value=[])
    transceiver._ctx_consensus_outcome = Mock(return_value=([], [], [], [], set()))
    transceiver._transfer_worker = _FakeTransferWorker()
    transceiver._close_failed_sessions = Mock()

    completed, failed = transceiver.check_context_transfer_status(at_least_request_num=0)

    assert completed == [] and failed == []
    transceiver._dist.allreduce.assert_called_once()
    transceiver._ctx_consensus.assert_not_called()  # idle fast-path skipped the consensus

    # Non-zero global terminal count => fast-path does not skip; consensus runs.
    transceiver._dist.allreduce = Mock(return_value=2)
    transceiver.check_context_transfer_status(at_least_request_num=0)
    transceiver._ctx_consensus.assert_called_once()


def test_tx_session_blocking_wait_retries_wait_slices_until_complete() -> None:
    task = _FakeTask(TaskStatus.INIT, wait_result=[False, True])
    session = _make_tx_session([task])

    assert session.wait_complete() == WaitResult.COMPLETED
    assert task.wait_calls == [0.25, 0.25]


def test_tx_session_blocking_wait_times_out_stalled_task_and_does_not_reset_deadline(
    monkeypatch,
) -> None:
    clock = _FakeClock()
    task = _FakeTask(TaskStatus.TRANSFERRING, wait_result=False, on_wait=clock.advance)
    session = _make_tx_session(
        [task],
        timeout_s=0.25,
        deadline_monotonic_s=0.6,
    )
    monkeypatch.setattr(
        "tensorrt_llm._torch.disaggregation.native.transfer.time.monotonic",
        clock.monotonic,
    )

    assert session.wait_complete(blocking=True) == WaitResult.TIMEOUT
    assert task.wait_calls == pytest.approx([0.25, 0.25, 0.1])
    assert not session._closed
    assert not session.has_failed()

    wait_call_count = len(task.wait_calls)
    assert session.wait_complete(blocking=True) == WaitResult.TIMEOUT
    assert len(task.wait_calls) == wait_call_count


def test_tx_session_blocking_wait_uses_finite_overall_fallback_when_unset(
    monkeypatch,
) -> None:
    clock = _FakeClock()
    task = _FakeTask(TaskStatus.TRANSFERRING, wait_result=False, on_wait=clock.advance)
    session = _make_tx_session([task], timeout_s=0.25)
    monkeypatch.setattr(
        "tensorrt_llm._torch.disaggregation.native.transfer._FALLBACK_TX_OVERALL_TIMEOUT_S",
        0.6,
    )
    monkeypatch.setattr(
        "tensorrt_llm._torch.disaggregation.native.transfer.time.monotonic",
        clock.monotonic,
    )

    assert session.wait_complete(blocking=True) == WaitResult.TIMEOUT
    assert task.wait_calls == pytest.approx([0.25, 0.25, 0.1])
    assert session._deadline_monotonic_s == pytest.approx(0.6)

    wait_call_count = len(task.wait_calls)
    assert session.wait_complete(blocking=True) == WaitResult.TIMEOUT
    assert len(task.wait_calls) == wait_call_count


def test_tx_session_completion_observed_at_deadline_wins_over_timeout(monkeypatch) -> None:
    clock = _FakeClock()
    task = _FakeTask(TaskStatus.TRANSFERRING, wait_result=False)

    def complete_at_deadline(timeout_s: Optional[float]) -> None:
        clock.advance(timeout_s)
        task.status = TaskStatus.TRANSFERRED

    task._on_wait = complete_at_deadline
    session = _make_tx_session(
        [task],
        timeout_s=0.25,
        deadline_monotonic_s=0.25,
    )
    monkeypatch.setattr(
        "tensorrt_llm._torch.disaggregation.native.transfer.time.monotonic",
        clock.monotonic,
    )

    assert session.wait_complete(blocking=True) == WaitResult.COMPLETED
    assert task.wait_calls == [0.25]


@pytest.mark.parametrize(
    ("terminal", "expected"),
    [
        ("completed", WaitResult.COMPLETED),
        ("failed", WaitResult.FAILED),
        ("cancelled", WaitResult.FAILED),
    ],
)
def test_tx_session_terminal_transition_during_deadline_read_wins_over_timeout(
    monkeypatch,
    terminal: str,
    expected: WaitResult,
) -> None:
    task = _FakeTask(TaskStatus.TRANSFERRING, wait_result=False)
    session = _make_tx_session(
        [task],
        timeout_s=0.25,
        deadline_monotonic_s=0.25,
    )

    def expire_after_terminal_transition() -> float:
        if terminal == "completed":
            task.status = TaskStatus.TRANSFERRED
        elif terminal == "failed":
            task.status = TaskStatus.ERROR
        else:
            session._terminal_status = SessionStatus.CANCELLED
        return 0.25

    monkeypatch.setattr(
        "tensorrt_llm._torch.disaggregation.native.transfer.time.monotonic",
        expire_after_terminal_transition,
    )

    assert session.wait_complete(blocking=True) == expected
    assert task.wait_calls == []


def test_tx_session_failure_observed_at_deadline_wins_over_timeout(monkeypatch) -> None:
    clock = _FakeClock()
    task = _FakeTask(TaskStatus.TRANSFERRING, wait_result=False)

    def fail_at_deadline(timeout_s: Optional[float]) -> None:
        clock.advance(timeout_s)
        task.status = TaskStatus.ERROR

    task._on_wait = fail_at_deadline
    session = _make_tx_session(
        [task],
        timeout_s=0.25,
        deadline_monotonic_s=0.25,
    )
    monkeypatch.setattr(
        "tensorrt_llm._torch.disaggregation.native.transfer.time.monotonic",
        clock.monotonic,
    )

    assert session.wait_complete(blocking=True) == WaitResult.FAILED
    assert task.wait_calls == [0.25]


def test_tx_session_cancellation_observed_at_deadline_wins_over_timeout(monkeypatch) -> None:
    clock = _FakeClock()
    task = _FakeTask(TaskStatus.TRANSFERRING, wait_result=False)
    session = _make_tx_session(
        [task],
        timeout_s=0.25,
        deadline_monotonic_s=0.25,
    )

    def cancel_at_deadline(timeout_s: Optional[float]) -> None:
        clock.advance(timeout_s)
        session._terminal_status = SessionStatus.CANCELLED

    task._on_wait = cancel_at_deadline
    monkeypatch.setattr(
        "tensorrt_llm._torch.disaggregation.native.transfer.time.monotonic",
        clock.monotonic,
    )

    assert session.wait_complete(blocking=True) == WaitResult.FAILED
    assert task.wait_calls == [0.25]


def test_tx_session_tasks_and_aux_share_one_deadline(monkeypatch) -> None:
    clock = _FakeClock()
    first_wait_durations = iter([0.5, 0.1])

    def advance_first_task(_timeout_s: Optional[float]) -> None:
        clock.advance(next(first_wait_durations))

    first_task = _FakeTask(
        TaskStatus.TRANSFERRING,
        wait_result=[False, True],
        on_wait=advance_first_task,
    )
    second_task = _FakeTask(
        TaskStatus.TRANSFERRING,
        wait_result=True,
        on_wait=lambda _timeout_s: clock.advance(0.2),
    )
    aux_task = _FakeTask(
        TaskStatus.TRANSFERRING,
        wait_result=False,
        on_wait=clock.advance,
    )
    session = _make_tx_session(
        [first_task, second_task],
        need_aux=True,
        aux_task=aux_task,
        timeout_s=0.5,
        deadline_monotonic_s=1.0,
    )
    monkeypatch.setattr(
        "tensorrt_llm._torch.disaggregation.native.transfer.time.monotonic",
        clock.monotonic,
    )

    assert session.wait_complete(blocking=True) == WaitResult.TIMEOUT
    assert first_task.wait_calls == pytest.approx([0.5, 0.5])
    assert second_task.wait_calls == pytest.approx([0.4])
    assert aux_task.wait_calls == pytest.approx([0.2])


def test_tx_session_first_send_anchors_deadline_once(monkeypatch) -> None:
    clock = _FakeClock(now_s=10.0)
    sender = Mock()
    sender._get_req_info.return_value = {}
    params = SimpleNamespace(
        schedule_style="CONTEXT_FIRST",
        disagg_request_id=31,
        ctx_request_id=None,
    )
    monkeypatch.setattr(
        "tensorrt_llm._torch.disaggregation.native.transfer.time.monotonic",
        clock.monotonic,
    )
    monkeypatch.setattr(
        "tensorrt_llm._torch.disaggregation.native.transfer.tensorrt_llm.bindings.global_steady_clock_now",
        Mock(return_value=123),
    )
    session = TxSession(
        request_id=31,
        params=params,
        sender=sender,
        prompt_len=8,
        timeout_s=0.25,
        overall_timeout_s=2.0,
        prompt_embeds_digest=None,
    )

    assert session._deadline_monotonic_s is None
    session.send((Mock(is_last=False)))
    assert session._deadline_monotonic_s == 12.0

    clock.advance(0.5)
    session.send((Mock(is_last=False)))
    assert session._deadline_monotonic_s == 12.0
    assert sender.dispatch_task.call_count == 2
    session.close()


def _make_cache_config(**overrides) -> SimpleNamespace:
    """SimpleNamespace standing in for CacheTransceiverConfig.

    Every attribute the KvCacheTransceiverV2 constructor reads must be present here.
    """
    fields = dict(
        _rank_info_auth_key=None,
        kv_transfer_timeout_ms=60_000,
        kv_transfer_poll_interval_ms=5_000,
        kv_transfer_sender_future_timeout_ms=1_000,
        kv_cache_bounce_size_mb=0,
        agent_bounce_params=None,
        nixl_progress_thread_delay_us=2000,
        nixl_num_workers=None,
        enable_nixl_numa_affinity=True,
        enable_fabric_d2d_transfer=False,
        enable_pipelined_transfer=False,
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


def _construct_worker_config(
    monkeypatch, cache_config, *, world_size=1, allgather=None
) -> TransferWorkerConfig:
    """Build a KvCacheTransceiverV2 with all collectives/native setup mocked out.

    Returns the TransferWorkerConfig it wired.
    """
    monkeypatch.delenv("TRTLLM_ENABLE_KV_TRANSFER_LIFECYCLE_ENFORCEMENT", raising=False)
    monkeypatch.delenv("TRTLLM_ENABLE_FP4_MLA_KV_OWNERSHIP_BRIDGE", raising=False)
    worker = SimpleNamespace(page_table=None)
    worker_constructor = Mock(return_value=worker)
    monkeypatch.setattr(
        "tensorrt_llm._torch.disaggregation.transceiver.TransferWorker",
        worker_constructor,
    )
    monkeypatch.setattr(
        "tensorrt_llm._torch.disaggregation.transceiver.create_cache_reuse_adapter",
        Mock(return_value=Mock()),
    )
    monkeypatch.setattr(
        "tensorrt_llm._torch.disaggregation.transceiver.torch.cuda.current_device",
        Mock(return_value=0),
    )
    monkeypatch.setattr(
        KvCacheTransceiverV2,
        "_broadcast_instance_name",
        (lambda _self: "ctx"),
    )
    monkeypatch.setattr(
        KvCacheTransceiverV2,
        "_broadcast_context_endpoint",
        (lambda _self: "endpoint"),
    )
    monkeypatch.setattr(
        KvCacheTransceiverV2,
        "_init_sync_policy",
        (lambda _self: None),
    )
    monkeypatch.setattr(
        KvCacheTransceiverV2,
        "_exchange_rank_info",
        (lambda _self: None),
    )
    # Everything the constructor can reach, not only what it reaches with these values: the
    # world-size and helix reads sit behind an env check, a monkeypatch and `cp_size == 1`.
    mapping = SimpleNamespace(
        rank=0,
        cp_size=1,
        world_size=world_size,
        pp_size=1,
        has_cp_helix=lambda: False,
        cp_config={},
        tp_rank=0,
        tp_size=1,
        enable_attention_dp=False,
    )

    KvCacheTransceiverV2(
        mapping=mapping,
        dist=Mock(allgather=Mock(side_effect=allgather or (lambda value: [value] * world_size))),
        kv_cache_manager=make_host_cache_manager(max_batch_size=4),
        cache_transceiver_config=cache_config,
    )

    worker_config = worker_constructor.call_args.args[0]
    assert isinstance(worker_config, TransferWorkerConfig)
    return worker_config


def _patch_multi_rank_recovery(monkeypatch, *, handle_retirement: bool, qualify: Mock) -> None:
    """Make a two-rank MPI executor whose recovery qualification ``qualify`` decides."""
    monkeypatch.setattr(
        transfer_mod.NixlTransferAgent, "supports_handle_retirement", handle_retirement
    )
    monkeypatch.setattr(transceiver_mod, "ENABLE_MULTI_DEVICE", True)
    monkeypatch.setattr(transceiver_mod, "mpi_disabled", lambda: False)
    monkeypatch.setattr(transceiver_mod, "_retirement_executor_comm", qualify)


def test_old_binding_disables_recovery_before_mpi_qualification(monkeypatch) -> None:
    qualify = Mock(side_effect=ValueError("MPI_THREAD_MULTIPLE is required"))
    _patch_multi_rank_recovery(monkeypatch, handle_retirement=False, qualify=qualify)
    config = _construct_worker_config(monkeypatch, _make_cache_config(), world_size=2)
    qualify.assert_not_called()
    assert config.recovery_fatal_callback is None
    assert not transfer_mod.agent_recovery_supported(False, False, 0)


@pytest.mark.parametrize("unqualified_rank", [None, 0, 1])
def test_recovery_falls_back_when_rank_lacks_executor_mpi(monkeypatch, unqualified_rank) -> None:
    monkeypatch.setattr(transfer_mod, "use_pure_python_transfer_agent", lambda: False)
    communicator = Mock()
    error = "MPI world differs from executor Mapping"
    qualify = Mock(
        return_value=communicator,
        side_effect=ValueError(error) if unqualified_rank == 0 else None,
    )
    _patch_multi_rank_recovery(monkeypatch, handle_retirement=True, qualify=qualify)

    def allgather(vote):
        return [vote, (True, error) if len(vote) == 2 and unqualified_rank == 1 else vote]

    config = _construct_worker_config(
        monkeypatch, _make_cache_config(), world_size=2, allgather=allgather
    )
    if unqualified_rank is None:
        assert isinstance(config.recovery_fatal_callback, MethodType)
        assert config.recovery_fatal_callback.__self__._retirement_mpi_comm is communicator
    else:
        assert config.recovery_fatal_callback is None


@pytest.mark.parametrize("ownership_enabled", [False, True])
def test_transceiver_activates_fail_stop_only_for_ownership_bridge(
    monkeypatch: pytest.MonkeyPatch, ownership_enabled: bool
) -> None:
    """Only an opt-in bridge with a qualified executor world enables fail-stop."""
    from tensorrt_llm._torch.disaggregation import transceiver as transceiver_module

    def _mock_bridge_profile(
        mapping: Mapping,
        kv_cache_manager: KVCacheManagerV2,
        cache_transceiver_config: CacheTransceiverConfig,
        *,
        enabled: bool | None = None,
    ) -> bool:
        return ownership_enabled

    monkeypatch.setattr(
        transceiver_module,
        "_validate_fp4_mla_bridge_profile",
        _mock_bridge_profile,
    )
    communicator = Mock()
    qualify_world = Mock(return_value=communicator)
    monkeypatch.setattr(
        transceiver_module,
        "_retirement_executor_comm",
        (qualify_world),
    )
    config = _construct_worker_config(monkeypatch, _make_cache_config())
    assert config.enforce_physical_ownership is ownership_enabled
    callback = config.quiescence_fatal_callback
    if ownership_enabled:
        assert isinstance(callback, MethodType)
        assert callback.__func__ is KvCacheTransceiverV2._fail_unproven_transfer
        assert isinstance(callback.__self__, KvCacheTransceiverV2)
        assert callback.__self__._kv_cache_manager is config.kv_cache_manager
        assert callback.__self__._retirement_mpi_comm is communicator
        qualify_world.assert_called_once_with(callback.__self__._mapping, warn=False)
    else:
        assert callback is None
        qualify_world.assert_not_called()


@pytest.mark.parametrize(
    ("transfer_timeout_ms", "sender_wait_ms", "expected_timeout_s", "expected_slice_s"),
    [
        (60_000, 1_000, 60.0, 1.0),
        (60_000, None, 60.0, None),
    ],
)
def test_transceiver_wires_separate_sender_slice_and_overall_timeout(
    monkeypatch,
    transfer_timeout_ms: Optional[int],
    sender_wait_ms: Optional[int],
    expected_timeout_s: Optional[float],
    expected_slice_s: Optional[float],
) -> None:
    worker_config = _construct_worker_config(
        monkeypatch,
        _make_cache_config(
            kv_transfer_timeout_ms=transfer_timeout_ms,
            kv_transfer_sender_future_timeout_ms=sender_wait_ms,
        ),
    )
    assert worker_config.tx_timeout_s == expected_slice_s
    assert worker_config.tx_overall_timeout_s == expected_timeout_s
    assert worker_config.rx_timeout_s == expected_timeout_s


@pytest.mark.parametrize("bounce_size_mb", [0, 384])
def test_transceiver_routes_bounce_capacity_to_agent_buffer(
    monkeypatch, bounce_size_mb: int
) -> None:
    params = {"min_descriptor_count": "1"} if bounce_size_mb else None
    worker_config = _construct_worker_config(
        monkeypatch,
        _make_cache_config(kv_cache_bounce_size_mb=bounce_size_mb, agent_bounce_params=params),
    )
    assert worker_config.agent_buffer_size_mb == bounce_size_mb
    assert worker_config.agent_bounce_params == params


@pytest.mark.parametrize(
    ("recovery_available", "requested", "expected_enabled", "expect_warning"),
    [
        (True, True, True, False),
        (False, True, False, True),
        (True, False, False, False),
    ],
)
def test_transceiver_gates_fabric_d2d_on_agent_recovery(
    monkeypatch,
    recovery_available: bool,
    requested: bool,
    expected_enabled: bool,
    expect_warning: bool,
) -> None:
    from tensorrt_llm._torch.disaggregation import transceiver as transceiver_mod

    warnings: list[str] = []
    monkeypatch.setattr(
        transceiver_mod,
        "agent_recovery_supported",
        lambda *_args, **_kwargs: recovery_available,
    )
    monkeypatch.setattr(
        transceiver_mod.logger, "warning", lambda msg, *a, **kw: warnings.append(str(msg))
    )
    worker_config = _construct_worker_config(
        monkeypatch,
        _make_cache_config(enable_fabric_d2d_transfer=requested),
    )
    assert worker_config.enable_fabric_d2d_transfer is expected_enabled
    if expect_warning:
        assert any("enable_fabric_d2d_transfer" in msg for msg in warnings), warnings
    else:
        assert not any("enable_fabric_d2d_transfer" in msg for msg in warnings), warnings


def test_fabric_d2d_receiver_deregister_and_sender_peer_cleanup() -> None:
    from tensorrt_llm._torch.disaggregation.native.transfer import (
        MessageType,
        Receiver,
        Sender,
        _TransferNotSubmittedError,
    )

    # Receiver built via __new__ with no _agent attribute must shut down cleanly (matches fail-stop tests).
    bare_receiver = object.__new__(Receiver)
    bare_receiver._sessions = {}
    bare_receiver._sessions_lock = threading.Lock()
    bare_receiver._shutdown = False
    bare_receiver._dealers = {}
    bare_receiver._messenger = Mock()
    bare_receiver.shutdown()

    # Receiver.shutdown with cleared _sender_ep_instance_map and a fabric-off replacement agent
    # must still deregister from every retained dealer when _fabric_d2d_enabled is sticky True.
    receiver = object.__new__(Receiver)
    receiver._agent = SimpleNamespace(fabric_d2d_enabled=False)
    receiver._fabric_d2d_enabled = True
    receiver._registrar = SimpleNamespace(
        self_rank_info=SimpleNamespace(instance_name="gen_inst", instance_rank=1)
    )
    receiver._sender_ep_instance_map = {}
    sent_messages: list[tuple[str, list[bytes]]] = []

    def _make_dealer(ep: str):
        d = Mock()
        d.try_send.side_effect = lambda msg: (sent_messages.append((ep, msg)), True)[1]
        return d

    receiver._dealers = {
        "tcp://ctx:5001": _make_dealer("tcp://ctx:5001"),
        "tcp://ctx:5002": _make_dealer("tcp://ctx:5002"),
    }
    receiver._get_or_connect_dealer = lambda ep: receiver._dealers[ep]
    receiver._sessions = {}
    receiver._sessions_lock = threading.Lock()
    receiver._shutdown = False
    receiver._messenger = Mock()
    receiver.shutdown()
    assert sent_messages == [
        ("tcp://ctx:5001", [MessageType.DEREGISTER_RANK_INFO, b"gen_inst1"]),
        ("tcp://ctx:5002", [MessageType.DEREGISTER_RANK_INFO, b"gen_inst1"]),
    ]

    # Sender._deregister_peer_rank prunes all peer tables immediately (even when _agent_failed
    # or after a ZMQ DEALER reconnect with a new routing id) and defers invalidate_remote_agent
    # until in-flight peer leases drain.
    sender = object.__new__(Sender)
    sender._shutdown_requested = False
    sender._agent_failed = False
    sender._fabric_d2d_enabled = True
    sender._agent = Mock(fabric_d2d_enabled=True)
    sender._loaded_remote_agents_lock = threading.Lock()
    sender._loaded_remote_agents = {"gen_inst1", "gen_inst2"}
    sender._remote_agent_descriptors = {"gen_inst1": b"d1", "gen_inst2": b"d2"}
    sender._deferred_remote_agents = {"gen_inst2": (b"d2", 0.0)}
    sender._peer_load_failures = {"gen_inst1": 1, "gen_inst2": 1}
    sender._peer_rebuild_descriptors = {"gen_inst1": b"d1", "gen_inst2": b"d2"}
    sender._peer_transfer_counts = {}
    sender._deregistering_peers = set()
    req1 = (SimpleNamespace(remote_name="gen_inst1"),)

    # Active lease on gen_inst1 defers invalidation and fences new leases, even from a new send_id.
    with sender._peer_transfers(req1):
        sender._deferred_remote_agents["gen_inst1"] = (b"d1", 0.0)
        sender._deregister_peer_rank(
            b"reconnected_id1", [MessageType.DEREGISTER_RANK_INFO, b"gen_inst1"]
        )
        assert "gen_inst1" not in sender._remote_agent_descriptors
        assert "gen_inst1" not in sender._deferred_remote_agents
        assert "gen_inst1" not in sender._peer_load_failures
        assert "gen_inst1" not in sender._peer_rebuild_descriptors
        assert "gen_inst1" in sender._deregistering_peers
        sender._agent.invalidate_remote_agent.assert_not_called()
        with pytest.raises(_TransferNotSubmittedError, match="deregistering"):
            with sender._peer_transfers(req1):
                pass
    # Exiting the outer lease automatically invalidates the departed peer without manual cleanup.
    sender._agent.invalidate_remote_agent.assert_called_once_with("gen_inst1")
    assert "gen_inst1" not in sender._loaded_remote_agents
    assert "gen_inst1" not in sender._deregistering_peers
    assert "gen_inst1" not in sender._peer_transfer_counts

    # Even while _agent_failed is True, deregistration prunes descriptors so recovery won't replay.
    sender._agent_failed = True
    sender._deregister_peer_rank(
        b"reconnected_id2", [MessageType.DEREGISTER_RANK_INFO, b"gen_inst2"]
    )
    assert "gen_inst2" not in sender._remote_agent_descriptors
    assert "gen_inst2" not in sender._deferred_remote_agents
    assert "gen_inst2" not in sender._loaded_remote_agents
    assert sender._agent.invalidate_remote_agent.call_count == 1


def test_fabric_d2d_receiver_shutdown_delivers_deregister_over_real_zmq() -> None:
    """Exercise bounded linger delivery on a real local ZMQMessenger DEALER->ROUTER pair."""
    from tensorrt_llm._torch.disaggregation.native.messenger import ZMQMessenger
    from tensorrt_llm._torch.disaggregation.native.transfer import MessageType, Receiver

    router = ZMQMessenger(mode="ROUTER")
    ready_ev = threading.Event()
    dereg_ev = threading.Event()
    received: list[list[bytes]] = []

    def on_msg(frames: list[bytes]) -> None:
        payload = frames[1:]
        received.append(payload)
        if payload and payload[0] == MessageType.REGISTER_RANK_INFO:
            ready_ev.set()
        elif payload and payload[0] == MessageType.DEREGISTER_RANK_INFO:
            dereg_ev.set()

    router.start_listener(on_msg)
    dealer = None
    try:
        dealer = ZMQMessenger(mode="DEALER", endpoint=router.endpoint)
        dealer.send([MessageType.REGISTER_RANK_INFO, b"probe"])
        assert ready_ev.wait(timeout=5.0), "ROUTER did not receive readiness frame"

        stop_lingers: list[Optional[int]] = []
        orig_stop = dealer.stop

        def _recording_stop(linger_ms: Optional[int] = None) -> None:
            stop_lingers.append(linger_ms)
            orig_stop(linger_ms=linger_ms)

        dealer.stop = _recording_stop  # type: ignore[method-assign]

        receiver = object.__new__(Receiver)
        receiver._agent = SimpleNamespace(fabric_d2d_enabled=True)
        receiver._fabric_d2d_enabled = True
        receiver._registrar = SimpleNamespace(
            self_rank_info=SimpleNamespace(instance_name="zmq_gen", instance_rank=0)
        )
        receiver._sender_ep_instance_map = {}
        receiver._dealers = {router.endpoint: dealer}
        receiver._get_or_connect_dealer = lambda ep: receiver._dealers[ep]
        receiver._sessions = {}
        receiver._sessions_lock = threading.Lock()
        receiver._shutdown = False
        receiver._messenger = Mock()
        receiver.shutdown()

        assert len(stop_lingers) == 1
        assert stop_lingers[0] is not None and 0 < stop_lingers[0] <= 500
        assert dereg_ev.wait(timeout=5.0), f"DEREGISTER_RANK_INFO not delivered: {received}"
        dereg_payloads = [p for p in received if p[0] == MessageType.DEREGISTER_RANK_INFO]
        assert dereg_payloads == [[MessageType.DEREGISTER_RANK_INFO, b"zmq_gen0"]]
    finally:
        if dealer is not None:
            dealer.stop()
        router.stop()


@pytest.mark.parametrize(
    ("delay_us", "num_workers", "enable_numa"),
    [
        (None, None, False),
        (1500, 4, True),
    ],
)
def test_transceiver_routes_nixl_tuning_to_worker_config(
    monkeypatch, delay_us: Optional[int], num_workers: Optional[int], enable_numa: bool
) -> None:
    default_worker_cfg = TransferWorkerConfig(
        kv_cache_manager=make_host_cache_manager(),
        device_id=0,
        instance_name="ctx",
    )
    assert default_worker_cfg.agent_progress_thread_delay_us is None
    assert default_worker_cfg.agent_num_workers is None
    assert default_worker_cfg.agent_enable_numa_affinity is False

    worker_config = _construct_worker_config(
        monkeypatch,
        _make_cache_config(
            nixl_progress_thread_delay_us=delay_us,
            nixl_num_workers=num_workers,
            enable_nixl_numa_affinity=enable_numa,
        ),
    )
    assert worker_config.agent_progress_thread_delay_us == delay_us
    assert worker_config.agent_num_workers == num_workers
    assert worker_config.agent_enable_numa_affinity is enable_numa


def test_transceiver_warns_when_pure_python_agent_ignores_explicit_nixl_tuning(
    monkeypatch,
) -> None:
    import tensorrt_llm._torch.disaggregation.nixl.agent as nixl_agent_mod

    class _FakePurePyAgent:
        pass

    warnings: list[str] = []
    monkeypatch.setattr(nixl_agent_mod, "NixlTransferAgent", _FakePurePyAgent)
    monkeypatch.setattr(
        transceiver_mod.logger, "warning", lambda msg, *a, **kw: warnings.append(msg)
    )

    cfg = _make_cache_config(nixl_progress_thread_delay_us=0, enable_nixl_numa_affinity=False)
    cfg.model_fields_set = {"nixl_progress_thread_delay_us", "enable_nixl_numa_affinity"}
    _construct_worker_config(monkeypatch, cfg)

    assert any(
        "enable_nixl_numa_affinity" in msg and "nixl_progress_thread_delay_us" in msg
        for msg in warnings
    ), warnings


def test_transceiver_rejects_unset_transfer_timeout() -> None:
    cache_config = SimpleNamespace(
        kv_transfer_timeout_ms=None,
        kv_transfer_poll_interval_ms=5_000,
        kv_transfer_sender_future_timeout_ms=1_000,
    )

    with pytest.raises(
        ValueError,
        match="KvCacheTransceiverV2 requires a finite kv_transfer_timeout_ms",
    ):
        KvCacheTransceiverV2(
            mapping=Mock(),
            dist=Mock(),
            kv_cache_manager=make_host_cache_manager(),
            cache_transceiver_config=cache_config,
        )


def test_transfer_worker_passes_overall_timeout_to_tx_session(monkeypatch) -> None:
    session_constructor = Mock(return_value=Mock())
    monkeypatch.setattr(
        "tensorrt_llm._torch.disaggregation.native.transfer.TxSession",
        session_constructor,
    )
    worker = object.__new__(TransferWorker)
    worker._config = TransferWorkerConfig(
        kv_cache_manager=Mock(),
        device_id=0,
        instance_name="ctx",
        tx_timeout_s=0.25,
        tx_overall_timeout_s=60.0,
    )
    worker._sender = Mock()
    worker._aux_buffer = Mock()
    request = LlmRequest(
        request_id=41,
        max_new_tokens=1,
        input_tokens=[0] * 128,
        sampling_config=SamplingConfig(1),
        is_streaming=False,
    )
    request.py_disaggregated_params = DisaggregatedParams(disagg_request_id=41)

    worker.create_tx_session(request)

    session_constructor.assert_called_once_with(
        request_id=41,
        params=request.py_disaggregated_params,
        sender=worker._sender,
        aux_buffer=worker._aux_buffer,
        timeout_s=0.25,
        prompt_len=128,
        overall_timeout_s=60.0,
        retirement_watchdog=None,
        prompt_embeds_digest=None,
    )


def test_context_transfer_status_block_all_drains_wait_slices_before_close() -> None:
    task = _FakeTask(TaskStatus.INIT, wait_result=[False, True])
    session = _make_tx_session([task])
    transceiver = _make_transceiver({15: session}, {15: _FakeRequest()})

    completed, failed = transceiver.check_context_transfer_status(None)

    assert completed == [15]
    assert failed == []
    assert task.wait_calls == [0.25, 0.25]
    assert session._closed
    assert 15 not in transceiver._send_sessions


def test_tx_session_blocking_wait_treats_cancelled_session_as_terminal() -> None:
    task = _FakeTask(TaskStatus.TRANSFERRING, wait_result=False)
    session = _make_tx_session([task])
    session._terminal_status = SessionStatus.CANCELLED

    assert session.wait_complete(blocking=True) == WaitResult.FAILED
    assert task.wait_calls == []


def test_tx_session_blocking_wait_observes_cancellation_between_slices() -> None:
    task = _FakeTask(TaskStatus.TRANSFERRING, wait_result=False)
    session = _make_tx_session([task])
    wait = task.wait

    def cancel_during_wait(timeout: Optional[float] = None) -> bool:
        result = wait(timeout)
        session._terminal_status = SessionStatus.CANCELLED
        return result

    task.wait = cancel_during_wait

    assert session.wait_complete(blocking=True) == WaitResult.FAILED
    assert task.wait_calls == [0.25]


@pytest.mark.parametrize("timeout_s", [None, 0.0, -1.0])
def test_tx_session_blocking_wait_uses_fallback_without_positive_timeout(
    timeout_s: Optional[float],
) -> None:
    task = _FakeTask(TaskStatus.TRANSFERRING, wait_result=False)
    session = _make_tx_session([task], timeout_s=timeout_s)
    wait = task.wait

    def cancel_during_wait(timeout: Optional[float] = None) -> bool:
        result = wait(timeout)
        session._terminal_status = SessionStatus.CANCELLED
        return result

    task.wait = cancel_during_wait

    assert session.wait_complete(blocking=True) == WaitResult.FAILED
    assert task.wait_calls == [1.0]


def test_tx_session_blocking_wait_treats_task_failure_as_terminal() -> None:
    failed_task = _FakeTask(TaskStatus.ERROR)
    pending_task = _FakeTask(TaskStatus.TRANSFERRING, wait_result=[False, True])
    session = _make_tx_session([failed_task, pending_task])

    assert session.wait_complete(blocking=True) == WaitResult.FAILED
    assert failed_task.wait_calls == []
    # A failed task event does not prove sibling physical writers quiesced, so
    # precheck callers retain the wave instead of treating failure as drained.
    assert pending_task.wait_calls == []


def test_tx_session_blocking_wait_detects_failed_sibling_behind_pending_task() -> None:
    pending_task = _FakeTask(TaskStatus.TRANSFERRING, wait_result=False)
    failed_task = _FakeTask(TaskStatus.TRANSFERRING)
    session = _make_tx_session([pending_task, failed_task])

    def fail_sibling(_timeout: Optional[float]) -> None:
        failed_task.status = TaskStatus.ERROR

    pending_task._on_wait = fail_sibling

    assert session.wait_complete(blocking=True) == WaitResult.FAILED
    assert pending_task.wait_calls == [0.25]
    assert failed_task.wait_calls == []


def test_tx_session_blocking_wait_retries_aux_wait_slices() -> None:
    kv_task = _FakeTask(TaskStatus.TRANSFERRED)
    aux_task = _FakeTask(TaskStatus.INIT, wait_result=[False, True])
    session = _make_tx_session([kv_task], need_aux=True, aux_task=aux_task)

    assert session.wait_complete(blocking=True) == WaitResult.COMPLETED
    assert kv_task.wait_calls == []
    assert aux_task.wait_calls == [0.25, 0.25]


def test_tx_session_blocking_aux_wait_observes_cancellation_between_slices() -> None:
    kv_task = _FakeTask(TaskStatus.TRANSFERRED)
    aux_task = _FakeTask(TaskStatus.TRANSFERRING, wait_result=False)
    session = _make_tx_session([kv_task], need_aux=True, aux_task=aux_task)
    wait = aux_task.wait

    def cancel_during_wait(timeout: Optional[float] = None) -> bool:
        result = wait(timeout)
        session._terminal_status = SessionStatus.CANCELLED
        return result

    aux_task.wait = cancel_during_wait

    assert session.wait_complete(blocking=True) == WaitResult.FAILED
    assert kv_task.wait_calls == []
    assert aux_task.wait_calls == [0.25]


def test_tx_session_blocking_wait_fails_missing_required_aux() -> None:
    task = _FakeTask(TaskStatus.TRANSFERRED)
    session = _make_tx_session([task], need_aux=True)

    assert session.wait_complete(blocking=True) == WaitResult.FAILED
    assert session.status == SessionStatus.ERROR
    assert isinstance(session.exception, RuntimeError)
    assert task.wait_calls == []


def test_generation_first_tx_session_nonblocking_missing_aux_stays_pending() -> None:
    task = _FakeTask(TaskStatus.TRANSFERRED)
    session = _make_tx_session([task], need_aux=True)

    assert session.wait_complete(blocking=False) is None
    assert session.status == SessionStatus.TRANSFERRING
    assert session.exception is None
    assert task.wait_calls == []


def test_tx_session_wait_complete_nonblocking_returns_none_without_waiting() -> None:
    task = _FakeTask(TaskStatus.TRANSFERRING)
    session = _make_tx_session([task])

    assert session.wait_complete(blocking=False) is None
    assert task.wait_calls == []


def test_tx_session_wait_complete_nonblocking_reports_later_task_error() -> None:
    pending_task = _FakeTask(TaskStatus.TRANSFERRING)
    failed_task = _FakeTask(TaskStatus.ERROR)
    session = _make_tx_session([pending_task, failed_task])

    assert session.wait_complete(blocking=False) == WaitResult.FAILED
    assert pending_task.wait_calls == []
    assert failed_task.wait_calls == []


def test_tx_session_has_failed_reports_task_error() -> None:
    task = _FakeTask(TaskStatus.ERROR)
    session = _make_tx_session([task])

    assert session.has_failed()


def test_check_context_runs_consensus_after_a_send() -> None:
    # Once the worker has sent, the ctx consensus runs as usual.
    transceiver = _make_transceiver({})
    transceiver._ever_had_send_session = True
    transceiver._ctx_need_tp_sync = True
    transceiver._ctx_consensus = Mock(return_value=[])
    transceiver._ctx_consensus_outcome = Mock(return_value=([], [], [], [], set()))

    transceiver.check_context_transfer_status(0)
    transceiver._ctx_consensus.assert_called_once()


def test_prepare_context_requests_skips_consensus_when_nothing_waiting() -> None:
    # With nothing waiting on any rank, prepare_context_requests returns before the consensus; the
    # waiting set is the same on every rank.
    transceiver = _make_transceiver({})
    transceiver._wait_reqs = {}
    transceiver._ctx_consensus = Mock(side_effect=AssertionError("consensus must be skipped"))

    transceiver.prepare_context_requests([])
    transceiver._ctx_consensus.assert_not_called()


# ---------------------------------------------------------------------------
# _poll_sessions_for_interval clamp (nvbugs 6647405)
#
# The idle executor loop calls check_context_transfer_status(1) on every
# iteration where no batch is scheduled. The poll's exit condition
# (completed + failed >= wait_num) can only ever count in-flight sessions, so
# with _send_sessions empty the target used to be unsatisfiable and the helper
# slept out the full kv_transfer_sender_future_timeout_ms (default 1000 ms)
# per idle iteration, delaying scheduling of newly arrived requests.
# ---------------------------------------------------------------------------


def _make_bare_transceiver() -> KvCacheTransceiverV2:
    """Bare instance; _poll_sessions_for_interval only needs _collect_done."""
    return object.__new__(KvCacheTransceiverV2)


class _PollFakeSession:
    """Session stub that flips to completed after an optional wall-clock delay."""

    def __init__(self, complete_after_s: Optional[float] = None, failed: bool = False) -> None:
        self._failed = failed
        self._complete_at = (
            time.monotonic() + complete_after_s if complete_after_s is not None else None
        )

    def is_completed(self) -> bool:
        return self._complete_at is not None and time.monotonic() >= self._complete_at

    def has_failed(self) -> bool:
        return self._failed

    def wait_complete(self, blocking: bool = False) -> None:
        pass


class _PumpDrivenSession(_PollFakeSession):
    """Completes only after wait_complete has been pumped, never by wall clock."""

    def __init__(self, pumps_to_complete: int) -> None:
        super().__init__()
        self._pumps_left = pumps_to_complete
        self._done = False

    def is_completed(self) -> bool:
        return self._done

    def wait_complete(self, blocking: bool = False) -> None:
        self._pumps_left -= 1
        if self._pumps_left <= 0:
            self._done = True


_POLL_INTERVAL_MS = 1000


def test_poll_interval_empty_sessions_returns_immediately() -> None:
    """No in-flight session: the unsatisfiable target must not sleep out the interval."""
    tc = _make_bare_transceiver()
    start = time.monotonic()
    tc._poll_sessions_for_interval({}, {}, 1, _POLL_INTERVAL_MS)
    assert time.monotonic() - start < 0.1


def test_poll_interval_wait_num_clamped_to_session_count() -> None:
    """A target above len(sessions) waits only for what can actually complete."""
    tc = _make_bare_transceiver()
    sessions = {1: _PollFakeSession(complete_after_s=0.05)}
    start = time.monotonic()
    tc._poll_sessions_for_interval(sessions, {1: object()}, 2, _POLL_INTERVAL_MS)
    elapsed = time.monotonic() - start
    assert elapsed < 0.5
    assert sessions[1].is_completed()


def test_poll_interval_waits_for_inflight_completion() -> None:
    """An in-flight session is still awaited (the PR #17535 semantics are kept)."""
    tc = _make_bare_transceiver()
    sessions = {1: _PollFakeSession(complete_after_s=0.05)}
    start = time.monotonic()
    tc._poll_sessions_for_interval(sessions, {1: object()}, 1, _POLL_INTERVAL_MS)
    elapsed = time.monotonic() - start
    assert 0.04 <= elapsed < 0.5
    assert sessions[1].is_completed()


def test_poll_interval_deadline_bounds_never_completing_session() -> None:
    """A session that never completes releases the caller at the deadline."""
    tc = _make_bare_transceiver()
    sessions = {1: _PollFakeSession(complete_after_s=None)}
    start = time.monotonic()
    tc._poll_sessions_for_interval(sessions, {1: object()}, 1, 100)
    elapsed = time.monotonic() - start
    assert 0.09 <= elapsed < 1.0


def test_poll_interval_failed_session_counts_toward_target() -> None:
    """A failed session satisfies the exit condition without waiting."""
    tc = _make_bare_transceiver()
    sessions = {1: _PollFakeSession(failed=True)}
    start = time.monotonic()
    tc._poll_sessions_for_interval(sessions, {1: object()}, 1, _POLL_INTERVAL_MS)
    assert time.monotonic() - start < 0.1


def test_poll_interval_completed_session_releases_despite_inflight_peer() -> None:
    """One already-completed session satisfies wait_num=1 even with an in-flight peer."""
    tc = _make_bare_transceiver()
    sessions = {
        1: _PollFakeSession(complete_after_s=0.0),
        2: _PollFakeSession(complete_after_s=None),
    }
    reqs = {1: object(), 2: object()}
    start = time.monotonic()
    tc._poll_sessions_for_interval(sessions, reqs, 1, _POLL_INTERVAL_MS)
    assert time.monotonic() - start < 0.1


def test_poll_interval_pump_drives_completion() -> None:
    """Completion observed only through the wait_complete(blocking=False) pump exits the poll."""
    tc = _make_bare_transceiver()
    session = _PumpDrivenSession(pumps_to_complete=3)
    start = time.monotonic()
    tc._poll_sessions_for_interval({1: session}, {1: object()}, 1, _POLL_INTERVAL_MS)
    elapsed = time.monotonic() - start
    assert elapsed < 0.5
    assert session.is_completed()


# ---------------------------------------------------------------------------
# GEN idle receive-status skip: simulated ranks run check_gen_transfer_status in lockstep
# threads whose allgather is a barrier, so a rank that skips a collective its peers enter
# breaks the barrier.
# ---------------------------------------------------------------------------


class _GenCollective:
    def __init__(self, world_size: int) -> None:
        self.world_size = world_size
        self.barrier = threading.Barrier(world_size, timeout=5.0)
        self.slots: list = [None] * world_size
        self.calls = [0] * world_size

    def allgather_for(self, rank: int) -> Callable:
        def allgather(payload):
            self.calls[rank] += 1
            self.slots[rank] = payload
            self.barrier.wait()
            gathered = list(self.slots)
            self.barrier.wait()
            return gathered

        return allgather


class _RecvSession:
    def __init__(self) -> None:
        self.completed = False
        self.status = SessionStatus.READY
        self.transfer_end_time = None
        self.kv_cache_size_bytes = 0

    def is_completed(self) -> bool:
        return self.completed

    def has_failed(self) -> bool:
        return False

    def wait_complete(self, blocking: bool = False):
        return WaitResult.COMPLETED if self.completed else None

    def kv_write_verified(self) -> bool:
        return True

    def close(self) -> None:
        pass


class _RecvFetch:
    def __init__(self, fail: bool = False) -> None:
        self.session = None
        self.fail = fail

    def fetch(self, _extent, expected_write_bytes: int) -> None:
        if self.fail:
            raise RuntimeError("no peer")
        self.session = _RecvSession()


def _gen_request(rid: int) -> SimpleNamespace:
    return make_llm_request_stub(
        py_request_id=rid,
        request_id=rid,
        state=LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS,
        py_disaggregated_params=None,
        set_kv_cache_transfer_start=lambda _t: None,
        set_kv_cache_transfer_end=lambda _t: None,
        set_kv_cache_size=lambda _s: None,
        set_kv_cache_transfer_local_size=lambda _s: None,
    )


def _make_gen_ranks(world_size: int, fail_fetch: bool = False):
    collective = _GenCollective(world_size)
    ranks = []
    for rank in range(world_size):
        transceiver = object.__new__(KvCacheTransceiverV2)
        transceiver._init_receive_cancellation_state()
        transceiver._ever_had_recv_session = True
        transceiver._gen_need_sync = True
        transceiver._gen_allgather = collective.allgather_for(rank)
        transceiver._mapping = SimpleNamespace(
            world_size=world_size, enable_attention_dp=False, pp_size=1, cp_size=1
        )
        transceiver._dist = SimpleNamespace(rank=rank)
        transceiver._recv_sessions = {}
        transceiver._recv_reqs = {}
        transceiver._init_gen_idle_poll(True)
        transceiver._assert_disagg_history_declared = lambda _req: None
        transceiver._open_peer_source = lambda _req: _RecvFetch(fail_fetch)
        transceiver._create_cache_extent = lambda _req: SimpleNamespace(local=None)
        transceiver._page_table = None
        transceiver._kv_size_rank_factor = 1
        ranks.append(transceiver)
    return collective, ranks


def _lockstep(ranks, fn: Callable) -> list:
    """Run fn(rank_index, transceiver) on every rank concurrently; re-raise any failure."""
    results: list = [None] * len(ranks)
    errors: list = []

    def run(i: int) -> None:
        try:
            results[i] = fn(i, ranks[i])
        except BaseException as error:  # noqa: BLE001 - surfaced below
            errors.append(error)

    threads = [threading.Thread(target=run, args=(i,)) for i in range(len(ranks))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if errors:
        raise errors[0]
    return results


def _poll_gen(ranks) -> list:
    return _lockstep(ranks, lambda _i, t: t.check_gen_transfer_status(0))


def test_gen_idle_skip_session_on_one_rank_keeps_every_rank_polling() -> None:
    collective, ranks = _make_gen_ranks(2)
    # Rank 0 still holds a receive session (e.g. a cancel retired rank 1's first).
    ranks[0]._recv_sessions[7] = _RecvSession()
    ranks[0]._recv_reqs[7] = _gen_request(7)
    for _ in range(3):
        _poll_gen(ranks)
    assert collective.calls == [6, 6]
    assert not any(t._gen_idle_agreed for t in ranks)


def test_gen_idle_skip_failed_receive_resumes_polling() -> None:
    collective, ranks = _make_gen_ranks(2, fail_fetch=True)
    _poll_gen(ranks)
    assert all(t._gen_idle_agreed for t in ranks)
    for t in ranks:
        # A receive that fails before creating its session still clears the flag.
        with pytest.raises(RuntimeError):
            t.request_and_receive_async(_gen_request(9))
    assert not any(t._gen_idle_agreed for t in ranks)
    calls = list(collective.calls)
    _poll_gen(ranks)
    assert collective.calls == [c + 2 for c in calls]
    assert all(t._gen_idle_agreed for t in ranks)


def test_gen_idle_skip_staggered_transfers_keep_lockstep() -> None:
    # Shards finish in different rounds and receives arrive mid-flight and in the round the last
    # session retires; the idle flag is set only after a round in which no rank held a session.
    world = 4
    collective, ranks = _make_gen_ranks(world)

    def round_(admit=(), finish=None):
        # finish: {rid: [ranks whose shard completes in this round]}
        for rid, done_ranks in (finish or {}).items():
            for r in done_ranks:
                ranks[r]._recv_sessions[rid].completed = True

        def step(_i, t):
            for rid in admit:
                t.request_and_receive_async(_gen_request(rid))
            return t.check_gen_transfer_status(0)

        completed = [sorted(s[0]) for s in _lockstep(ranks, step)]
        assert all(c == completed[0] for c in completed), completed
        flags = {t._gen_idle_agreed for t in ranks}
        assert len(flags) == 1, flags
        if any(t._recv_sessions for t in ranks):
            assert flags == {False}
        assert len(set(collective.calls)) == 1, collective.calls
        return completed[0]

    assert round_() == [] and ranks[0]._gen_idle_agreed  # idle: one agreed round
    calls = list(collective.calls)
    assert round_() == [] and collective.calls == calls  # skipped on every rank
    assert round_(admit=(1, 2, 3)) == []  # the admission clears the flag on every rank
    assert round_(finish={1: [0, 1], 2: [2]}) == []  # partial shards: no consensus yet
    assert round_(finish={1: [2, 3]}) == [1]  # last shard of 1: retired on every rank together
    assert round_(admit=(4,), finish={2: [0, 1, 3], 3: [3]}) == [2]
    assert round_(finish={3: [0, 1, 2], 4: [0, 1, 2, 3]}) == [3, 4]
    assert not ranks[0]._gen_idle_agreed  # this round still gathered sessions
    assert round_() == [] and ranks[0]._gen_idle_agreed
    # A receive in the round in which the last session retires: the flag stays clear.
    assert round_(admit=(5,)) == []
    assert round_(admit=(6,), finish={5: [0, 1, 2, 3]}) == [5]
    assert not ranks[0]._gen_idle_agreed
    assert round_(finish={6: [0, 1, 2, 3]}) == [6]
    assert round_() == [] and ranks[0]._gen_idle_agreed
    calls = list(collective.calls)
    assert round_() == [] and collective.calls == calls


def test_gen_idle_skip_deferred_publication_keeps_lockstep() -> None:
    # A receive admitted in one round but started in staggered rounds: the admission report
    # clears the idle flag on every rank, and a deferred receive counts as a session until it
    # starts, so no rank enters a status collective its peers skip.
    world = 4
    collective, ranks = _make_gen_ranks(world)
    _poll_gen(ranks)
    assert all(t._gen_idle_agreed for t in ranks)

    def round_(start=(), admit=0):
        def step(i, t):
            if admit:
                t.set_gen_deferred_receives(admit)
            if i in start:
                t.request_and_receive_async(_gen_request(11))
                t.set_gen_deferred_receives(0)
            return t.check_gen_transfer_status(0)

        statuses = _lockstep(ranks, step)
        assert len(set(collective.calls)) == 1, collective.calls
        assert len({t._gen_idle_agreed for t in ranks}) == 1
        return [sorted(s[0]) for s in statuses]

    calls = list(collective.calls)
    round_(admit=1)  # admitted everywhere, started nowhere: no rank may stay idle
    assert collective.calls == [c + 2 for c in calls]
    assert not any(t._gen_idle_agreed for t in ranks)
    round_(start=(0, 2))
    assert not any(t._gen_idle_agreed for t in ranks)
    round_(start=(1, 3))
    for t in ranks:
        t._recv_sessions[11].completed = True
    assert round_() == [[11]] * world
    assert not any(t._recv_sessions for t in ranks)
    round_()
    assert all(t._gen_idle_agreed for t in ranks)


@pytest.mark.parametrize("writer_result", [AgentResult.SUCCESS, AgentResult.FAILED])
def test_sync_receive_timeout_keeps_destination_until_silent_writer_reports(
    writer_result: AgentResult, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A blocking receive whose wait expires before its only writer reported stays open.

    The writer was asked and may still be writing, so the timed-out receive is
    cancelled and kept tracked rather than closed; once the writer reports, the
    reaper retires it exactly once.
    """
    monkeypatch.setattr(transfer_mod.tensorrt_llm.bindings, "global_steady_clock_now", lambda: 0)
    rid = 141
    token = b"report-token"
    receiver = object.__new__(Receiver)
    receiver._enforce_physical_ownership = False
    receiver._sessions_lock = threading.Lock()
    receiver._sessions = {}
    receiver._pre_cancelled_rids = {}
    receiver._shutdown = False
    receiver._registrar = SimpleNamespace(
        self_rank_info=SimpleNamespace(instance_name="gen", instance_rank=0)
    )
    session = RxSession(
        request_id=rid,
        params=DisaggregatedParams(disagg_request_id=rid),
        receiver=receiver,
        timeout_s=0.01,
        prompt_embeds_digest=None,
    )

    def publish(task: KVRecvTask) -> None:
        task.expected_transfers = 1
        task._kv_result_report_tokens = {3: token}
        session.mark_transferring(task.slice_id)

    receiver.dispatch_task = publish
    session.receive(
        Chunk(
            block_ids_per_layer_groups=[],
            kind_per_layer_group=[],
            token_range=TokenRange(start=0, end=0),
            is_last=True,
        )
    )

    request = SimpleNamespace(
        request_id=rid,
        py_request_id=rid,
        py_disaggregated_params=DisaggregatedParams(disagg_request_id=rid),
    )
    transceiver = object.__new__(KvCacheTransceiverV2)
    transceiver._recv_sessions = {}
    transceiver._recv_reqs = {}
    transceiver._pending_rank_info_admissions = None
    transceiver._page_table = None
    transceiver._validate_bridge_req = lambda req, synchronous=False: True
    transceiver._create_cache_extent = lambda req: SimpleNamespace(local=None)
    transceiver._open_peer_source = lambda req: SimpleNamespace(
        fetch=lambda extent, expected_write_bytes: None
    )
    transceiver._legacy_session = lambda fetches: session
    monkeypatch.setattr(transceiver_mod, "_chunk_bytes_by_kind", lambda table, chunk: (0, 0))
    closes: list[bool] = []
    real_close = session.close

    def counted_close() -> bool:
        closes.append(real_close())
        return closes[-1]

    monkeypatch.setattr(session, "close", counted_close)

    transceiver.request_and_receive_sync(request)

    assert request.state == LlmRequestState.DISAGG_TRANS_ERROR
    # The expired wait committed a timeout, which the request keeps for accounting.
    assert session.timed_out is True
    assert request.py_kv_transfer_timed_out is True
    assert closes == []
    assert session.status == SessionStatus.CANCELLED
    assert transceiver._recv_sessions == {rid: session}
    assert transceiver._recv_reqs == {rid: request}
    assert transceiver.reap_sync_receives() is False
    assert closes == []

    session.process_kv_agent_result(3, 0, True, writer_result, token)
    assert transceiver.reap_sync_receives() is True
    assert closes == [True]
    assert transceiver._recv_sessions == {}
    assert transceiver._recv_reqs == {}
    assert transceiver.reap_sync_receives() is False
    assert closes == [True]
