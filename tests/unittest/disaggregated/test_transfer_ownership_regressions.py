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
"""Regressions for Python KV transfer ownership boundaries."""

from __future__ import annotations

import queue
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from types import MethodType, SimpleNamespace
from unittest.mock import DEFAULT, Mock

import numpy as np
import pytest
import torch
from profiler_test_utils import capture_cpu_event_names, mock_kv_transport, select_kv

import tensorrt_llm._torch.disaggregation.native.transfer as transfer_mod
import tensorrt_llm._torch.disaggregation.transceiver as transceiver_mod
from tensorrt_llm import DisaggregatedParams
from tensorrt_llm._torch.disaggregation.base import CacheKind, TokenRange
from tensorrt_llm._torch.disaggregation.base.transfer import SessionStatus, WaitResult
from tensorrt_llm._torch.disaggregation.native.extent import CacheExtent, Chunk
from tensorrt_llm._torch.disaggregation.native.kv_sleep import SleepWriterTracker
from tensorrt_llm._torch.disaggregation.native.messenger import ZMQMessenger
from tensorrt_llm._torch.disaggregation.native.transfer import (
    AgentResult,
    KVRecvTask,
    MessageType,
    Receiver,
    RxSession,
)
from tensorrt_llm._torch.disaggregation.orchestration.coordinator import DisaggTransferCoordinator
from tensorrt_llm._torch.disaggregation.profiler import KvTransferProfiler
from tensorrt_llm._torch.disaggregation.transceiver import KvCacheTransceiverV2
from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from tensorrt_llm._torch.pyexecutor.resource_manager import CacheTypeCpp
from tensorrt_llm.bindings import DataType, LlmRequestState
from tensorrt_llm.disaggregated_params import DisaggScheduleStyle

_KV_RESULT_REPORT_TOKEN = b"report-token-123"


def _publish_report_tokens(session, ranks=range(16)):
    """Publish the per-writer report tokens that Receiver.dispatch_task mints."""
    for task in getattr(session, "_kv_tasks", []):
        task._kv_result_report_tokens = {int(r): _KV_RESULT_REPORT_TOKEN for r in ranks}


def _sole_piece(block_ids_per_layer_groups=None, *, tokens=0, is_last=True) -> Chunk:
    """A transfer's only piece; nothing in this file exercises chunking."""
    groups = list(block_ids_per_layer_groups or [])
    return Chunk(
        block_ids_per_layer_groups=groups,
        kind_per_layer_group=[CacheKind.PAGED] * len(groups),
        token_range=TokenRange(start=0, end=tokens),
        is_last=is_last,
    )


def _start_checked_thread(
    target: Callable[[], None],
    results: queue.Queue[Exception | None],
) -> threading.Thread:
    """Start a daemon worker and surface expected assertion/runtime failures."""

    def run() -> None:
        try:
            target()
        except (AssertionError, RuntimeError, ValueError) as error:
            results.put(error)
        else:
            results.put(None)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread


def _raise_thread_errors(results: queue.Queue[Exception | None], expected: int) -> None:
    completed = []
    for _ in range(expected):
        try:
            completed.append(results.get_nowait())
        except queue.Empty as error:
            raise AssertionError("worker terminated with an unexpected exception") from error
    if not results.empty():
        raise AssertionError("worker reported more than one result")
    for error in completed:
        if error is not None:
            raise error


class _TrackingLock:
    """Record when one selected thread attempts to enter a critical section."""

    def __init__(self, race_outcomes: queue.Queue[str]) -> None:
        self._lock = threading.Lock()
        self._race_outcomes = race_outcomes
        self.tracked_thread_id: int | None = None

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        if threading.get_ident() == self.tracked_thread_id:
            if self._lock.acquire(blocking=False):
                return True
            self._race_outcomes.put("blocked")
            if not blocking:
                return False
        if timeout == -1:
            return self._lock.acquire(blocking)
        return self._lock.acquire(blocking, timeout)

    def release(self) -> None:
        self._lock.release()

    def __enter__(self) -> "_TrackingLock":
        self.acquire()
        return self

    def __exit__(self, _exc_type, _exc_value, _traceback) -> None:
        self.release()


class _ReceiverProbe:
    """Minimal receiver that publishes one destination to two writers."""

    _agent: SimpleNamespace
    _registrar: Mock
    _get_session: Callable[[int], RxSession]

    def __init__(self) -> None:
        self._enforce_physical_ownership = True
        self._session: RxSession | None = None
        self.clear_count = 0
        self.cancel_count = 0

    def setup_session(self, session: RxSession) -> None:
        self._session = session

    def dispatch_task(self, task: KVRecvTask) -> None:
        assert self._session is not None
        task.expected_transfers = 2
        self._session.mark_transferring(task.slice_id, writer_cohort={0, 1})

    def send_cancel_to_senders(self, _unique_rid: int, _sender_endpoints: set[str]) -> None:
        self.cancel_count += 1

    def clear_session(self, _unique_rid: int) -> None:
        self.clear_count += 1


class _OneSlotAllocator:
    """Model the caller that releases a request allocation on a True result."""

    def __init__(self, owner: int) -> None:
        self.owner: int | None = owner
        self.release_count = 0

    @property
    def is_reusable(self) -> bool:
        return self.owner is None

    def apply_reuse_decision(self, safe_to_reuse: bool) -> None:
        if safe_to_reuse and self.owner is not None:
            self.owner = None
            self.release_count += 1


def _make_rx_session(receiver: object, rid: int) -> RxSession:
    return RxSession(
        request_id=rid,
        params=DisaggregatedParams(disagg_request_id=rid),
        receiver=receiver,
        prompt_embeds_digest=None,
    )


def _make_bounce_receiver_probe() -> _ReceiverProbe:
    receiver = _ReceiverProbe()
    receiver._enforce_physical_ownership = False
    receiver._agent = SimpleNamespace(bounce_enabled=True)
    receiver._registrar = Mock()
    return receiver


def _make_owned_receiver() -> Receiver:
    receiver = object.__new__(Receiver)
    receiver._enforce_physical_ownership = True
    receiver._sessions_lock = threading.Lock()
    receiver._sessions = {}
    receiver._pre_cancelled_rids = {}
    receiver._shutdown = False
    receiver._ownership_admission_lock = threading.Lock()
    receiver._ownership_poisoned = None
    return receiver


@pytest.mark.cpu_only
def test_failed_writer_cannot_authorize_reuse_while_sibling_is_active() -> None:
    sibling_started = threading.Event()
    release_sibling = threading.Event()
    thread_results: queue.Queue[Exception | None] = queue.Queue()
    receiver = _ReceiverProbe()
    session = _make_rx_session(receiver, rid=41)
    session.receive(_sole_piece())
    request = SimpleNamespace(
        request_id=41,
        py_disaggregated_params=DisaggregatedParams(disagg_request_id=41),
    )
    transceiver = object.__new__(KvCacheTransceiverV2)
    transceiver._wait_reqs = {}
    transceiver._send_sessions = {}
    transceiver._send_reqs = {}
    transceiver._recv_sessions = {41: session}
    transceiver._recv_reqs = {41: request}
    allocator = _OneSlotAllocator(owner=41)

    def finish_sibling_writer() -> None:
        sibling_started.set()
        release_sibling.wait()
        _publish_report_tokens(session)
        session.process_kv_agent_result(
            peer_rank=1,
            receiver_slice_id=0,
            is_last_slice=True,
            status=AgentResult.SUCCESS,
            kv_result_report_token=_KV_RESULT_REPORT_TOKEN,
        )

    sibling_thread = _start_checked_thread(finish_sibling_writer, thread_results)
    try:
        assert sibling_started.wait(timeout=10)

        # Writer 0 is terminal, but writer 1 has not reported a terminal result
        # and may still write to the same receive-side KV allocation.
        _publish_report_tokens(session)
        session.process_kv_agent_result(
            peer_rank=0,
            receiver_slice_id=0,
            is_last_slice=True,
            status=AgentResult.FAILED,
            kv_result_report_token=_KV_RESULT_REPORT_TOKEN,
        )

        safe_to_reuse = transceiver.cancel_request(request)
        allocator.apply_reuse_decision(safe_to_reuse)

        assert safe_to_reuse is False, (
            "cancel_request() authorized receive-side KV reuse before every "
            "published writer reached a terminal physical state"
        )
        assert not allocator.is_reusable
        assert 41 in transceiver._recv_sessions
        assert receiver.clear_count == 0
    finally:
        release_sibling.set()
        sibling_thread.join(timeout=10)
    assert not sibling_thread.is_alive()
    _raise_thread_errors(thread_results, expected=1)

    # The allocation becomes reusable only after the remaining writer reports
    # a terminal physical result. Repeated cancellation must not clean it up
    # more than once.
    safe_to_reuse = transceiver.cancel_request(request)
    allocator.apply_reuse_decision(safe_to_reuse)
    assert safe_to_reuse is True
    assert allocator.is_reusable
    assert allocator.release_count == 1
    assert 41 not in transceiver._recv_sessions
    assert receiver.clear_count == 1
    repeated_decision = transceiver.cancel_request(request)
    assert repeated_decision is True
    allocator.apply_reuse_decision(repeated_decision)
    assert allocator.release_count == 1
    assert receiver.clear_count == 1


@pytest.mark.cpu_only
def test_pre_cancelled_rx_session_never_publishes_destination(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rid = 73
    receiver = object.__new__(Receiver)
    receiver._sessions_lock = threading.Lock()
    receiver._sessions = {}
    receiver._pre_cancelled_rids = {rid: True}
    receiver._enforce_physical_ownership = True
    receiver._shutdown = False
    receiver.dispatch_task = Mock()
    receiver.send_cancel_to_senders = Mock(return_value=None)

    monkeypatch.setattr(
        transfer_mod.tensorrt_llm.bindings,
        "global_steady_clock_now",
        lambda: 0,
    )

    session = _make_rx_session(receiver, rid)
    assert session.status == SessionStatus.CANCELLED

    session.receive(_sole_piece())

    assert (len(session._kv_tasks), receiver.dispatch_task.call_count) == (0, 0), (
        "a pre-cancelled receive session created and published a destination task"
    )


@pytest.mark.cpu_only
def test_remote_cancel_resolves_strong_owned_session() -> None:
    rid = 77
    receiver = object.__new__(Receiver)
    receiver._sessions_lock = threading.Lock()
    receiver._sessions = {}
    receiver._pre_cancelled_rids = {}
    receiver._enforce_physical_ownership = True
    receiver._shutdown = False
    receiver.send_cancel_to_senders = Mock(return_value=None)
    session = _make_rx_session(receiver, rid)

    assert receiver._sessions[rid] is session
    receiver._handle_cancel_session([MessageType.CANCEL_SESSION, str(rid).encode("ascii")])

    assert session.status == SessionStatus.CANCELLED
    receiver.send_cancel_to_senders.assert_not_called()


@pytest.mark.cpu_only
def test_remote_cancelled_session_is_retained_until_writers_drain() -> None:
    rid = 78
    request = SimpleNamespace(request_id=rid)
    session = SimpleNamespace(
        _enforce_physical_ownership=True,
        status=SessionStatus.CANCELLED,
        is_completed=Mock(return_value=False),
        has_failed=Mock(return_value=True),
        wait_complete=Mock(return_value=None),
        resources_drained=Mock(return_value=False),
        close=Mock(return_value=False),
    )
    transceiver = object.__new__(KvCacheTransceiverV2)
    transceiver._init_receive_cancellation_state()
    transceiver._ever_had_recv_session = True
    transceiver._gen_need_sync = False
    transceiver._init_gen_idle_poll(False)
    transceiver._mapping = SimpleNamespace(
        pp_size=1,
        enable_attention_dp=False,
        world_size=1,
    )
    transceiver._dist = SimpleNamespace(rank=0)
    transceiver._gen_allgather = Mock()
    transceiver._recv_sessions = {rid: session}
    transceiver._recv_reqs = {rid: request}

    completed, failed, cancelled = transceiver.check_gen_transfer_status(None)

    assert (completed, failed, cancelled) == ([], [], [])
    assert transceiver._recv_sessions[rid] is session
    assert transceiver._recv_reqs[rid] is request
    session.close.assert_not_called()


@pytest.mark.cpu_only
def test_failed_receive_session_is_retained_until_writers_drain() -> None:
    rid = 87
    request = SimpleNamespace(request_id=rid)
    session = SimpleNamespace(
        _enforce_physical_ownership=True,
        status=SessionStatus.ERROR,
        is_completed=Mock(return_value=False),
        has_failed=Mock(return_value=True),
        wait_complete=Mock(return_value=WaitResult.FAILED),
        resources_drained=Mock(return_value=False),
        close=Mock(return_value=True),
    )
    transceiver = object.__new__(KvCacheTransceiverV2)
    transceiver._init_receive_cancellation_state()
    transceiver._ever_had_recv_session = True
    transceiver._gen_need_sync = False
    transceiver._init_gen_idle_poll(False)
    transceiver._mapping = SimpleNamespace(
        pp_size=1,
        enable_attention_dp=False,
        world_size=1,
    )
    transceiver._dist = SimpleNamespace(rank=0)
    transceiver._gen_allgather = Mock()
    transceiver._recv_sessions = {rid: session}
    transceiver._recv_reqs = {rid: request}

    completed, failed, cancelled = transceiver.check_gen_transfer_status(None)

    assert (completed, failed, cancelled) == ([], [], [])
    assert transceiver._recv_sessions[rid] is session
    assert transceiver._recv_reqs[rid] is request
    session.close.assert_not_called()

    session.resources_drained.return_value = True
    completed, failed, cancelled = transceiver.check_gen_transfer_status(None)

    assert (completed, failed, cancelled) == ([], [rid], [])
    assert rid not in transceiver._recv_sessions
    assert rid not in transceiver._recv_reqs
    session.close.assert_called_once_with()


@pytest.mark.cpu_only
def test_failed_receive_consensus_waits_for_every_rank_to_drain() -> None:
    rid = 88
    request = SimpleNamespace(request_id=rid)
    session = SimpleNamespace(
        _enforce_physical_ownership=True,
        status=SessionStatus.ERROR,
        is_completed=Mock(return_value=False),
        has_failed=Mock(return_value=True),
        wait_complete=Mock(return_value=WaitResult.FAILED),
        resources_drained=Mock(return_value=False),
        close=Mock(return_value=True),
    )
    transceiver = object.__new__(KvCacheTransceiverV2)
    transceiver._init_receive_cancellation_state()
    transceiver._ever_had_recv_session = True
    transceiver._gen_need_sync = True
    transceiver._init_gen_idle_poll(False)
    transceiver._mapping = SimpleNamespace(
        pp_size=1,
        enable_attention_dp=False,
        world_size=2,
    )
    transceiver._dist = SimpleNamespace(rank=0)
    transceiver._recv_sessions = {rid: session}
    transceiver._recv_reqs = {rid: request}
    transceiver._gen_allgather = Mock(
        side_effect=[
            [[], []],
            [
                [[], [rid], [], [rid], [], []],
                [[], [], [], [], [], []],
            ],
        ]
    )

    completed, failed, cancelled = transceiver.check_gen_transfer_status(None)

    assert (completed, failed, cancelled) == ([], [], [])
    assert transceiver._recv_sessions[rid] is session
    session.close.assert_not_called()

    session.resources_drained.return_value = True
    transceiver._gen_allgather = Mock(
        side_effect=[
            [[rid], [rid]],
            [
                [[], [rid], [], [rid], [], []],
                [[], [rid], [], [rid], [], []],
            ],
        ]
    )

    completed, failed, cancelled = transceiver.check_gen_transfer_status(None)

    assert (completed, failed, cancelled) == ([], [rid], [])
    assert rid not in transceiver._recv_sessions
    assert rid not in transceiver._recv_reqs
    session.close.assert_called_once_with()


@pytest.mark.cpu_only
def test_non_terminal_writer_result_does_not_authorize_reuse() -> None:
    receiver = _ReceiverProbe()
    session = _make_rx_session(receiver, rid=80)
    session.receive(_sole_piece())

    _publish_report_tokens(session)
    session.process_kv_agent_result(
        peer_rank=0,
        receiver_slice_id=0,
        is_last_slice=False,
        status=AgentResult.SUCCESS,
        kv_result_report_token=_KV_RESULT_REPORT_TOKEN,
    )

    assert session.status == SessionStatus.TRANSFERRING
    assert not session.resources_drained()


@pytest.mark.cpu_only
def test_gen_first_no_retry_adp_count_seal_waits_for_one_writer_group(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rid = 94
    receiver = object.__new__(Receiver)
    receiver._sessions_lock = threading.Lock()
    receiver._sessions = {}
    receiver._pre_cancelled_rids = {}
    receiver._enforce_physical_ownership = True
    receiver._shutdown = False
    receiver_req = SimpleNamespace(
        unique_rid=rid,
        slice_id=0,
        to_bytes=Mock(return_value=b"receiver-request"),
    )
    receiver._build_recv_req_info = Mock(return_value=receiver_req)
    overlaps = {
        0: SimpleNamespace(ranks=[0, 1]),
        1: SimpleNamespace(ranks=[2, 3]),
    }
    receiver._registrar = SimpleNamespace(
        get_peer_overlap=Mock(side_effect=lambda _peer, dp_rank: overlaps[dp_rank]),
        self_rank_info=SimpleNamespace(instance_name="gen", instance_rank=0),
    )
    receiver._get_sender_info = Mock(
        return_value=SimpleNamespace(
            sender_endpoints={rank: f"tcp://sender-{rank}" for rank in range(4)},
            dp_size=2,
        )
    )
    publication_order: list[tuple[str, int]] = []
    published_ranks: list[int] = []
    captured_timestamps: list[tuple[int, int]] = []
    publication_timestamps: dict[int, tuple[int, int]] = {}
    fast_response_timestamps: dict[int, tuple[int, int]] = {}

    def request_sender_data(endpoint: str, _payload: bytes, _token: bytes) -> None:
        rank = int(endpoint.rsplit("-", 1)[1])
        assert publication_order[-1][0] == "capture"
        publication_timestamps[rank] = captured_timestamps[-1]
        published_ranks.append(rank)
        publication_order.append(("send", rank))
        # Model a listener response that races ahead of the deferred event
        # emission after this send returns.
        fast_response_timestamps[rank] = (
            captured_timestamps[-1][0] + 50,
            captured_timestamps[-1][1] + 50,
        )
        publication_order.append(("result", rank))

    def capture_timestamp() -> tuple[int, int]:
        index = len(captured_timestamps)
        timestamp = (index + 100, index + 200)
        captured_timestamps.append(timestamp)
        publication_order.append(("capture", index))
        return timestamp

    def emit_event(event: str, **kwargs) -> None:
        if event == "gen_request_data_sent":
            rank = kwargs["peer_rank"]
            assert kwargs["request_id"] == rid
            assert kwargs["request_id_scope"] == "run"
            assert kwargs["timestamp"] == publication_timestamps[rank]
            assert kwargs["timestamp"][0] < fast_response_timestamps[rank][0]
            publication_order.append(("emit", rank))

    receiver._request_sender_data = request_sender_data
    session = RxSession(
        request_id=rid,
        params=DisaggregatedParams(
            disagg_request_id=rid,
            ctx_dp_rank=None,
            schedule_style=DisaggScheduleStyle.GENERATION_FIRST,
        ),
        receiver=receiver,
        prompt_embeds_digest=None,
    )
    task = session.prepare_receive(_sole_piece())
    assert task is not None

    monkeypatch.setattr(
        transfer_mod.disagg_diagnostics,
        "DISAGG_TRANSFER_DIAGNOSTICS_ENABLED",
        True,
    )
    monkeypatch.setattr(
        transfer_mod.disagg_diagnostics,
        "capture_timestamp",
        capture_timestamp,
    )
    monkeypatch.setattr(transfer_mod.disagg_diagnostics, "emit_event", emit_event)
    session.dispatch_prepared_receive(task)

    assert task.expected_transfers == 2
    assert {f"tcp://sender-{rank}" for rank in published_ranks} == {
        f"tcp://sender-{rank}" for rank in range(4)
    }
    assert len(published_ranks) == 4
    assert publication_order == [
        *(
            entry
            for index, rank in enumerate(published_ranks)
            for entry in (("capture", index), ("send", rank), ("result", rank))
        ),
        *(("emit", rank) for rank in published_ranks),
    ]
    _publish_report_tokens(session)
    session.process_kv_agent_result(
        peer_rank=2,
        receiver_slice_id=0,
        is_last_slice=True,
        status=AgentResult.FAILED,
        kv_result_report_token=_KV_RESULT_REPORT_TOKEN,
    )
    assert task.status == transfer_mod.TaskStatus.ERROR
    assert not task.resources_drained

    _publish_report_tokens(session)
    session.process_kv_agent_result(
        peer_rank=3,
        receiver_slice_id=0,
        is_last_slice=True,
        status=AgentResult.SUCCESS,
        kv_result_report_token=_KV_RESULT_REPORT_TOKEN,
    )
    assert task.resources_drained
    assert task.status == transfer_mod.TaskStatus.ERROR
    assert session.close() is False

    session.process_aux_agent_result(peer_rank=2, status=AgentResult.FAILED)
    assert session.close() is False
    session.process_aux_agent_result(peer_rank=3, status=AgentResult.SUCCESS)
    assert session.close() is True


@pytest.mark.cpu_only
@pytest.mark.parametrize("writer_settles_before_failure", [False, True])
def test_partial_publication_waits_for_queued_writer_success(
    monkeypatch: pytest.MonkeyPatch,
    writer_settles_before_failure: bool,
) -> None:
    rid = 86
    queued_endpoints: list[str] = []
    receiver = object.__new__(Receiver)
    receiver._sessions_lock = threading.Lock()
    receiver._sessions = {}
    receiver._pre_cancelled_rids = {}
    receiver._enforce_physical_ownership = True
    receiver._shutdown = False
    # This fixture delivers one result inline from the publication callback.
    # Production results arrive on the listener thread after the send returns.
    receiver._ownership_admission_lock = threading.RLock()
    receiver._ownership_poisoned = None
    receiver._dealers = {}
    receiver_req = SimpleNamespace(
        unique_rid=rid,
        slice_id=0,
        mamba_state_index=None,
        to_bytes=Mock(return_value=b"receiver-request"),
    )
    receiver._build_recv_req_info = Mock(return_value=receiver_req)
    overlap = SimpleNamespace(ranks=[0, 1])
    receiver._registrar = SimpleNamespace(
        get_peer_overlap=Mock(return_value=overlap),
        self_rank_info=SimpleNamespace(instance_name="gen", instance_rank=0),
    )
    receiver._get_sender_info = Mock(
        return_value=SimpleNamespace(
            sender_endpoints={0: "tcp://sender-0", 1: "tcp://sender-1"},
            dp_size=1,
        )
    )

    def request_sender_data(endpoint: str, _payload: bytes, _token: bytes) -> None:
        if endpoint == "tcp://sender-1":
            raise RuntimeError("writer 1 publication failed after writer 0")
        queued_endpoints.append(endpoint)
        if writer_settles_before_failure:
            _publish_report_tokens(session)
            session.process_kv_agent_result(
                peer_rank=0,
                receiver_slice_id=0,
                is_last_slice=True,
                status=AgentResult.SUCCESS,
                kv_result_report_token=_KV_RESULT_REPORT_TOKEN,
            )

    receiver._request_sender_data = request_sender_data
    emit_event = Mock()
    monkeypatch.setattr(
        transfer_mod.disagg_diagnostics,
        "DISAGG_TRANSFER_DIAGNOSTICS_ENABLED",
        True,
    )
    monkeypatch.setattr(transfer_mod.disagg_diagnostics, "emit_event", emit_event)
    monkeypatch.setattr(
        transfer_mod.tensorrt_llm.bindings,
        "global_steady_clock_now",
        lambda: 0,
    )
    session = RxSession(
        request_id=rid,
        params=DisaggregatedParams(
            disagg_request_id=rid,
            ctx_dp_rank=0,
            schedule_style=DisaggScheduleStyle.GENERATION_FIRST,
        ),
        receiver=receiver,
        prompt_embeds_digest=None,
    )

    with pytest.raises(RuntimeError, match="writer 1 publication failed"):
        session.receive(_sole_piece())

    assert queued_endpoints == ["tcp://sender-0"]
    request_data_events = [
        call for call in emit_event.call_args_list if call.args == ("gen_request_data_sent",)
    ]
    assert len(request_data_events) == 1
    assert request_data_events[0].kwargs["request_id"] == rid
    assert request_data_events[0].kwargs["peer_rank"] == 0
    if not writer_settles_before_failure:
        assert not session.resources_drained()

        # Only writer 0's REQUEST_DATA was successfully queued. The destination
        # remains owned until that writer reports terminal physical evidence.
        _publish_report_tokens(session)
        session.process_kv_agent_result(
            peer_rank=0,
            receiver_slice_id=0,
            is_last_slice=True,
            status=AgentResult.SUCCESS,
            kv_result_report_token=_KV_RESULT_REPORT_TOKEN,
        )

    assert session.status == SessionStatus.ERROR
    assert not session.resources_drained()
    session.process_aux_agent_result(0, AgentResult.FAILED)
    assert session.resources_drained()
    assert session.close() is True
    assert rid not in receiver._sessions


@pytest.mark.cpu_only
def test_aborted_publication_cannot_complete_during_failure_unwind() -> None:
    published_writers = {0}

    class _FailureWindowReceiver(_ReceiverProbe):
        def dispatch_task(self, task: KVRecvTask) -> None:
            assert self._session is not None
            task.expected_transfers = 1
            original_abort = task.abort_publication

            def abort_then_deliver_success(writers: set[int]) -> None:
                original_abort(writers)
                _publish_report_tokens(self._session)
                self._session.process_kv_agent_result(
                    peer_rank=0,
                    receiver_slice_id=0,
                    is_last_slice=True,
                    status=AgentResult.SUCCESS,
                    kv_result_report_token=_KV_RESULT_REPORT_TOKEN,
                )
                assert task.status == transfer_mod.TaskStatus.TRANSFERRING

            task.abort_publication = abort_then_deliver_success

            def fail_after_publication() -> None:
                raise RuntimeError("publication failed after writer 0 was queued")

            self._session.try_begin_transfer(
                task.slice_id,
                {"tcp://sender-0"},
                writer_cohort={0},
                publish=fail_after_publication,
                published_writers=published_writers,
            )

    receiver = _FailureWindowReceiver()
    session = _make_rx_session(receiver, rid=91)

    with pytest.raises(RuntimeError, match="publication failed"):
        session.receive(_sole_piece())

    assert session.status == SessionStatus.ERROR
    assert session.resources_drained()
    assert session.close() is True


@pytest.mark.cpu_only
def test_out_of_cohort_writer_cannot_authorize_reuse() -> None:
    receiver = _ReceiverProbe()
    session = _make_rx_session(receiver, rid=82)
    session.receive(_sole_piece())

    with pytest.raises(RuntimeError, match="outside the sealed cohort"):
        _publish_report_tokens(session)
        session.process_kv_agent_result(
            peer_rank=2,
            receiver_slice_id=0,
            is_last_slice=True,
            status=AgentResult.SUCCESS,
            kv_result_report_token=_KV_RESULT_REPORT_TOKEN,
        )

    assert not session.resources_drained()
    # Invalid evidence intentionally fails closed. Avoid a noisy best-effort
    # destructor close for this hand-built, resource-free unit-test fixture.
    session._closed = True
    receiver._session = None


@pytest.mark.cpu_only
def test_cancel_after_publication_cannot_overtake_request_data(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rid = 79
    request_data_started = threading.Event()
    finish_request_data = threading.Event()
    race_outcomes: queue.Queue[str] = queue.Queue()
    protocol_order: list[str] = []
    initial_cancel_outcome: str | None = None
    thread_results: queue.Queue[Exception | None] = queue.Queue()
    result_recorded = threading.Event()

    receiver = object.__new__(Receiver)
    receiver._sessions_lock = threading.Lock()
    receiver._sessions = {}
    receiver._pre_cancelled_rids = {}
    receiver._enforce_physical_ownership = True
    receiver._shutdown = False
    receiver._dealers = {}
    receiver._build_recv_req_info = Mock(
        return_value=SimpleNamespace(
            unique_rid=rid,
            slice_id=0,
            mamba_state_index=None,
            to_bytes=Mock(return_value=b"receiver-request"),
        )
    )
    overlap = SimpleNamespace(ranks=[0])
    receiver._registrar = SimpleNamespace(get_peer_overlap=Mock(return_value=overlap))
    receiver._get_sender_info = Mock(
        return_value=SimpleNamespace(
            sender_endpoints={0: "tcp://sender-0"},
            tp_size=1,
            pp_size=1,
            dp_size=1,
            attention=None,
        )
    )

    def request_sender_data(_endpoint: str, _receiver_info_bytes: bytes, _token: bytes) -> None:
        protocol_order.append("request_data_started")
        request_data_started.set()
        assert finish_request_data.wait(timeout=10)
        protocol_order.append("request_data_sent")

    def send_cancel_to_senders(_unique_rid: int, _sender_endpoints: set[str]) -> None:
        protocol_order.append("cancel_sent")
        race_outcomes.put("cancel_sent")

    receiver._request_sender_data = request_sender_data
    receiver.send_cancel_to_senders = send_cancel_to_senders

    monkeypatch.setattr(
        transfer_mod.tensorrt_llm.bindings,
        "global_steady_clock_now",
        lambda: 0,
    )

    session = RxSession(
        request_id=rid,
        params=DisaggregatedParams(disagg_request_id=rid, ctx_dp_rank=0),
        receiver=receiver,
        prompt_embeds_digest=None,
    )
    publication_lock = _TrackingLock(race_outcomes)
    session._publication_lock = publication_lock

    def receive() -> None:
        session.receive(_sole_piece())

    def cancel() -> None:
        publication_lock.tracked_thread_id = threading.get_ident()
        session.cancel()

    def finish_writer() -> None:
        _publish_report_tokens(session)
        session.process_kv_agent_result(
            peer_rank=0,
            receiver_slice_id=0,
            is_last_slice=True,
            status=AgentResult.FAILED,
            kv_result_report_token=_KV_RESULT_REPORT_TOKEN,
        )
        result_recorded.set()

    receive_thread = _start_checked_thread(receive, thread_results)
    cancel_thread = None
    result_thread = None
    try:
        assert request_data_started.wait(timeout=10)
        cancel_thread = _start_checked_thread(cancel, thread_results)
        initial_cancel_outcome = race_outcomes.get(timeout=10)
        result_thread = _start_checked_thread(finish_writer, thread_results)
        assert result_recorded.wait(timeout=5), (
            "terminal writer evidence must not wait for REQUEST_DATA publication"
        )
        assert not session.resources_drained(), (
            "terminal writer evidence authorized reuse before REQUEST_DATA publication finished"
        )
    finally:
        finish_request_data.set()
        receive_thread.join(timeout=10)
        if cancel_thread is not None:
            cancel_thread.join(timeout=10)
        if result_thread is not None:
            result_thread.join(timeout=10)

    assert not receive_thread.is_alive()
    assert cancel_thread is not None and not cancel_thread.is_alive()
    assert result_thread is not None and not result_thread.is_alive()
    _raise_thread_errors(thread_results, expected=3)
    assert initial_cancel_outcome == "blocked"
    assert session.resources_drained()
    assert protocol_order == ["request_data_started", "request_data_sent", "cancel_sent"], (
        "cancellation overtook an already-authorized REQUEST_DATA publication"
    )


@pytest.mark.cpu_only
def test_cancel_before_dispatch_closes_unpublished_task() -> None:
    rid = 81
    receiver = _ReceiverProbe()
    session = _make_rx_session(receiver, rid)
    task = session.prepare_receive(_sole_piece())
    assert task is not None

    assert session.cancel_local()

    with pytest.raises(RuntimeError, match="became terminal before publication"):
        session.dispatch_prepared_receive(task)

    assert session.status == SessionStatus.CANCELLED
    assert task.resources_drained


@pytest.mark.cpu_only
@pytest.mark.parametrize("direction", ("send", "recv"))
def test_cancel_request_retains_session_when_close_refuses(direction: str) -> None:
    rid = 83
    request = SimpleNamespace(
        request_id=rid,
        py_disaggregated_params=DisaggregatedParams(disagg_request_id=rid),
    )
    session = SimpleNamespace(
        cancel=Mock(),
        has_transferring_tasks=Mock(return_value=False),
        close=Mock(return_value=False),
    )
    transceiver = object.__new__(KvCacheTransceiverV2)
    transceiver._wait_reqs = {}
    transceiver._send_sessions = {rid: session} if direction == "send" else {}
    transceiver._send_reqs = {rid: request} if direction == "send" else {}
    transceiver._recv_sessions = {rid: session} if direction == "recv" else {}
    transceiver._recv_reqs = {rid: request} if direction == "recv" else {}

    assert transceiver.cancel_request(request) is False
    sessions = transceiver._send_sessions if direction == "send" else transceiver._recv_sessions
    requests = transceiver._send_reqs if direction == "send" else transceiver._recv_reqs
    assert sessions[rid] is session
    assert requests[rid] is request
    session.close.assert_called_once_with()

    session.close.return_value = True
    assert transceiver.cancel_request(request) is True
    assert sessions == {}
    assert requests == {}


class _LegacyReceiverProbe:
    """Receiver without physical ownership that publishes one destination to its writers."""

    _enforce_physical_ownership = False

    def __init__(self, expected_writers: int = 1) -> None:
        self.expected_writers = expected_writers
        self.cancel_count = 0
        self.clear_count = 0

    def setup_session(self, _session: RxSession) -> None:
        pass

    def dispatch_task(self, task: KVRecvTask) -> None:
        task.expected_transfers = self.expected_writers

    def send_cancel_to_senders(self, _unique_rid: int, _sender_endpoints: set[str]) -> None:
        self.cancel_count += 1

    def clear_session(self, _unique_rid: int) -> None:
        self.clear_count += 1


def _legacy_cancel_transceiver(rid: int, session: RxSession) -> tuple[KvCacheTransceiverV2, object]:
    """A transceiver holding one legacy receive session and its request."""
    request = SimpleNamespace(
        request_id=rid,
        py_disaggregated_params=DisaggregatedParams(disagg_request_id=rid),
        py_kv_transfer_timed_out=False,
        py_kv_transfer_committed_cause=None,
    )
    transceiver = object.__new__(KvCacheTransceiverV2)
    transceiver._init_receive_cancellation_state()
    transceiver._wait_reqs = {}
    transceiver._send_sessions = {}
    transceiver._send_reqs = {}
    transceiver._recv_sessions = {rid: session}
    transceiver._recv_reqs = {rid: request}
    return transceiver, request


def _profile_legacy_receive(
    monkeypatch: pytest.MonkeyPatch, owner: KvCacheTransceiverV2, rid: int
) -> None:
    """Open the fixture's session on submission so the profiler sees the first admission."""
    session = owner._recv_sessions.pop(rid)

    def admit(req: object) -> None:
        owner._recv_sessions[rid] = session
        session.receive(_sole_piece())

    mock_kv_transport(monkeypatch, owner, "request_and_receive_async", admit)
    select_kv(monkeypatch)
    owner._kv_profiler = KvTransferProfiler(owner, "NIXL", 0)


def _report_writer(session: RxSession, peer_rank: int, status: AgentResult) -> None:
    session.process_kv_agent_result(
        peer_rank=peer_rank,
        receiver_slice_id=0,
        is_last_slice=True,
        status=status,
        kv_result_report_token=_KV_RESULT_REPORT_TOKEN,
    )


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("committed", "expected_cause"),
    [("failure", "error"), ("timeout-then-failure", "timeout"), (None, None)],
    ids=["writer-failed", "timeout-wins", "cancel-only"],
)
def test_cancel_request_keeps_a_committed_legacy_receive_outcome(
    committed: str | None, expected_cause: str | None
) -> None:
    """The committed outcome survives the cancel that makes the legacy session report CANCELLED."""
    rid = 84
    receiver = _LegacyReceiverProbe()
    session = _make_rx_session(receiver, rid=rid)
    session.receive(_sole_piece())
    _publish_report_tokens(session)
    if committed == "timeout-then-failure":
        session._logical_outcomes.timeout()
    if committed is not None:
        _report_writer(session, 0, AgentResult.FAILED)
        assert session.status is SessionStatus.ERROR
    transceiver, request = _legacy_cancel_transceiver(rid, session)

    assert transceiver.cancel_request(request) is True

    # The cancel replaces the public status; the committed outcome is kept.
    assert session.status is SessionStatus.CANCELLED
    # A timeout is a committed failure too; it wins the recorded cause.
    assert session.committed_failure is (committed is not None)
    assert request.py_kv_transfer_committed_cause == expected_cause
    # Only the poll path sets the executor's timeout flag.
    assert request.py_kv_transfer_timed_out is False
    assert transceiver._recv_sessions == transceiver._recv_reqs == {}
    assert receiver.cancel_count == 1
    assert receiver.clear_count == 1


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "committed_cause", [None, "error", "timeout"], ids=["clean-cancel", "writer-failed", "timeout"]
)
def test_profiled_direct_legacy_receive_cancel(
    monkeypatch: pytest.MonkeyPatch, committed_cause: str | None
) -> None:
    """Direct cancellation traces the committed receive outcome once, after writer release."""
    rid = 84
    session = RxSession(
        request_id=rid,
        params=DisaggregatedParams(disagg_request_id=rid),
        receiver=_LegacyReceiverProbe(),
        timeout_s=0.05,
        prompt_embeds_digest=None,
    )
    owner, _ = _legacy_cancel_transceiver(rid, session)
    req = owner._recv_reqs[rid]
    req.prompt_len = 1
    req.state = LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS
    _profile_legacy_receive(monkeypatch, owner, rid)

    with capture_cpu_event_names("trtllm::kv_transfer_", "test::") as names:
        owner.request_and_receive_async(req)
        if committed_cause is not None:
            _publish_report_tokens(session, ranks=range(1))
            if committed_cause == "timeout":
                owner._ever_had_recv_session = True
                owner._gen_need_sync = False
                owner._gen_allgather = Mock(side_effect=AssertionError("unexpected collective"))
                assert session.mark_transferring(0)
                assert owner.check_gen_transfer_status(None) == ([], [], [])
                assert session.timed_out and owner.has_inflight_transfer(req)
            _report_writer(session, 0, AgentResult.FAILED)
            assert session.status is SessionStatus.ERROR
        with torch.profiler.record_function("test::direct_cancel"):
            assert owner.cancel_request(req) is True
        assert session.status is SessionStatus.CANCELLED
        assert req.py_kv_transfer_committed_cause == committed_cause
        assert req.state == LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS
        assert owner._recv_sessions == owner._recv_reqs == {}
        assert owner.cancel_request(req) is True

    terminal = "kv_transfer_failed" if committed_cause is not None else "kv_transfer_cancelled"
    assert names == ["trtllm::kv_transfer_submit", "test::direct_cancel", f"trtllm::{terminal}"]


@pytest.mark.cpu_only
def test_poll_reports_a_failure_committed_before_a_deferred_legacy_cancel() -> None:
    """A cancel that cannot retire yet must not hide the failure from the next poll."""
    rid = 85
    receiver = _LegacyReceiverProbe(expected_writers=2)
    session = _make_rx_session(receiver, rid=rid)
    session.receive(_sole_piece())
    _publish_report_tokens(session)
    _report_writer(session, 0, AgentResult.FAILED)
    transceiver, request = _legacy_cancel_transceiver(rid, session)

    # Writer 1 has not reported, so the failed receive stays open for it.
    assert transceiver.cancel_request(request) is False
    assert rid in transceiver._recv_sessions
    assert request.py_kv_transfer_committed_cause is None
    _report_writer(session, 1, AgentResult.SUCCESS)
    assert session.status is SessionStatus.CANCELLED

    transceiver._ever_had_recv_session = True
    transceiver._gen_need_sync = False
    transceiver._gen_allgather = Mock(side_effect=AssertionError("unexpected collective"))
    transceiver._gen_idle_agreed = False
    transceiver._gen_idle_probe = False
    transceiver._rank_info_start_failures = None
    transceiver._collect_done = Mock(return_value=([], []))
    transceiver._poll_rank_info_admissions = Mock(return_value=([rid], []))
    transceiver._build_to_process = Mock(return_value=[rid])
    transceiver._retirement_blocked = Mock(return_value=False)
    transceiver._gen_consensus_outcome = Mock(wraps=transceiver._gen_consensus_outcome)
    transceiver._dist = SimpleNamespace(rank=0)

    status = transceiver.check_gen_transfer_status(0)

    # Cancellation wins the outcome; the earlier failure reaches accounting.
    _, cancelled, failed, completed, _ = transceiver._gen_consensus_outcome.call_args.args
    assert (cancelled, failed, completed) == ([rid], [rid], [])
    assert status.cancelled_requests == [request]
    assert status.error_request_ids == []
    assert status.backend_failed_request_ids == (rid,)
    assert transceiver._recv_sessions == transceiver._recv_reqs == {}


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("first_report", "terminal"),
    [(AgentResult.FAILED, "kv_transfer_failed"), (AgentResult.SUCCESS, "kv_transfer_cancelled")],
)
def test_profiled_gen_poll_preserves_two_writer_cancellation(
    monkeypatch: pytest.MonkeyPatch, first_report: AgentResult, terminal: str
) -> None:
    """A cancelled receive reports its committed outcome only after both writers drain."""
    rid = 85
    receiver = _LegacyReceiverProbe(expected_writers=2)
    monkeypatch.setattr(receiver, "_registrar", Mock(), raising=False)
    session = _make_rx_session(receiver, rid)
    owner, _ = _legacy_cancel_transceiver(rid, session)
    req = owner._recv_reqs[rid]
    req.request_id = 9  # The backend reports the local transfer handle, 85.
    req.prompt_len = 1
    req.state = LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS
    owner._ever_had_recv_session = True
    owner._gen_need_sync = False
    owner._gen_allgather = Mock(side_effect=AssertionError("unexpected collective"))
    _profile_legacy_receive(monkeypatch, owner, rid)

    with capture_cpu_event_names("trtllm::kv_transfer_", "test::") as names:
        owner.request_and_receive_async(req)
        _publish_report_tokens(session, ranks=range(2))
        assert session.mark_transferring(0)
        _report_writer(session, 0, first_report)
        assert owner.cancel_request(req) is False
        assert owner.check_gen_transfer_status(0).cancelled_requests == []
        with torch.profiler.record_function("test::last_writer"):
            _report_writer(session, 1, AgentResult.SUCCESS)
        status = owner.check_gen_transfer_status(0)
        assert status.cancelled_requests == [req]
        assert status.completed_request_ids == status.error_request_ids == []
        assert status.backend_failed_request_ids == (
            (rid,) if first_report == AgentResult.FAILED else ()
        )
        assert req.state == LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS
        assert owner.check_gen_transfer_status(0).cancelled_requests == []

    assert names == ["trtllm::kv_transfer_submit", "test::last_writer", f"trtllm::{terminal}"]


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("committed", "expected"),
    [("failure", (0, 1, 0)), ("timeout", (0, 0, 1)), (None, (0, 0, 0))],
    ids=["failure-before-abort", "timeout-before-abort", "cancel-only"],
)
def test_direct_send_cancellation_keeps_a_committed_outcome(
    committed: str | None, expected: tuple[int, int, int]
) -> None:
    """A send retired by cancel_request still reports what it committed before the abort."""
    rid = 87
    request = SimpleNamespace(
        request_id=rid,
        py_request_id=rid,
        parent_request_id=None,
        is_child=False,
        py_disaggregated_params=DisaggregatedParams(disagg_request_id=rid),
        py_kv_send_session_retired=False,
        py_kv_transfer_timed_out=False,
        py_kv_transfer_committed_cause=None,
    )
    # A committed timeout is also a committed failure; the timeout wins.
    session = SimpleNamespace(
        cancel=Mock(),
        has_transferring_tasks=Mock(return_value=False),
        close=Mock(return_value=True),
        timed_out=committed == "timeout",
        committed_failure=committed is not None,
    )
    transceiver = object.__new__(KvCacheTransceiverV2)
    transceiver._wait_reqs = {}
    transceiver._send_sessions = {rid: session}
    transceiver._send_reqs = {rid: request}
    transceiver._recv_sessions = {}
    transceiver._recv_reqs = {}
    coordinator = DisaggTransferCoordinator(
        transceiver=transceiver,
        transfer_manager=None,
        kv_cache_manager=None,
        dist=SimpleNamespace(rank=0, tp_size=1, pp_size=1, cp_size=1, world_size=1),
        effects=Mock(),
        registry=SimpleNamespace(active_requests=lambda: [], canceled_request_ids=lambda: [rid]),
        enable_attention_dp=False,
        enable_transfer_metrics=True,
    )

    assert transceiver.cancel_request(request) is True
    # The executor's cancellation boundary counts the cause before it finishes the request.
    coordinator.record_cancelled_transfer_outcome(request)
    coordinator.record_cancelled_transfer_outcome(request)

    assert transceiver._send_sessions == transceiver._send_reqs == {}
    assert request.py_kv_send_session_retired is True
    assert request.py_kv_transfer_committed_cause == ("error" if committed == "failure" else None)
    assert coordinator.transfer_outcomes == expected


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("committed", "expected"),
    [
        ("failure", (0, 1, 0)),
        ("timeout", (0, 0, 1)),
        ("peer-timeout", (0, 0, 1)),
        (None, (0, 0, 0)),
    ],
    ids=["failure", "timeout", "peer-timeout", "cancel-only"],
)
def test_failed_send_poll_before_cancellation_counts_once(
    committed: str | None, expected: tuple[int, int, int]
) -> None:
    """A send the poll retires as failed, before any transfer claim, is counted at cancellation."""
    rid = 98
    request = SimpleNamespace(
        request_id=rid,
        py_request_id=rid,
        parent_request_id=None,
        is_child=False,
        py_disaggregated_params=DisaggregatedParams(disagg_request_id=rid),
        py_kv_send_session_retired=False,
        py_kv_transfer_timed_out=False,
        py_kv_transfer_committed_cause=None,
    )
    session = SimpleNamespace(
        _enforce_physical_ownership=False,
        status=SessionStatus.CANCELLED if committed is None else SessionStatus.ERROR,
        timed_out=committed == "timeout",
        committed_failure=committed is not None,
        is_completed=Mock(return_value=False),
        has_failed=Mock(return_value=True),
        has_transferring_tasks=Mock(return_value=False),
        wait_complete=Mock(return_value=WaitResult.FAILED),
        close=Mock(return_value=True),
        disagg_request_id=rid,
    )
    transceiver = object.__new__(KvCacheTransceiverV2)
    transceiver._ever_had_send_session = True
    transceiver._ctx_need_tp_sync = False
    transceiver._ctx_need_pp_sync = False
    transceiver._send_sessions = {rid: session}
    transceiver._send_reqs = {rid: request}
    transceiver._ctx_consensus = Mock(side_effect=lambda rids: rids)

    def outcome(_rids, cancelled, failed, completed, locally_quiesced):
        """Settle as the vote does, marking a timeout one peer rank observed."""
        if committed == "peer-timeout" and failed:
            request.py_kv_transfer_committed_cause = "timeout"
        return (
            cancelled,
            [rid for rid in failed if rid not in set(cancelled)],
            [rid for rid in completed if rid not in set(cancelled) | set(failed)],
            locally_quiesced,
            set(failed) & set(locally_quiesced),
        )

    transceiver._ctx_consensus_outcome = Mock(side_effect=outcome)
    transceiver._transfer_worker = SimpleNamespace(sweep_stale_req_infos=Mock())
    coordinator = DisaggTransferCoordinator(
        transceiver=transceiver,
        transfer_manager=None,
        kv_cache_manager=None,
        dist=SimpleNamespace(rank=0, tp_size=1, pp_size=1, cp_size=1, world_size=1),
        effects=Mock(),
        registry=SimpleNamespace(active_requests=lambda: [], canceled_request_ids=lambda: [rid]),
        enable_attention_dp=False,
        enable_transfer_metrics=True,
    )

    # The poll retires the session before the request holds a transfer claim.
    for _ in range(2):
        transceiver.check_context_transfer_status(None)
        assert transceiver._send_sessions == transceiver._send_reqs == {}
    # The client abort then finishes the request; its boundary counts the cause.
    coordinator.record_cancelled_transfer_outcome(request)
    coordinator.record_cancelled_transfer_outcome(request)

    assert request.py_kv_send_session_retired is True
    assert request.py_kv_transfer_committed_cause == {
        "failure": "error",
        "peer-timeout": "timeout",
    }.get(committed)
    assert request.py_kv_transfer_timed_out is (committed == "timeout")
    assert coordinator.transfer_outcomes == expected


@pytest.mark.cpu_only
def test_failed_session_is_not_reported_retired_when_close_refuses() -> None:
    rid = 89
    initial_state = object()
    request = SimpleNamespace(state=initial_state)
    session = SimpleNamespace(
        _enforce_physical_ownership=True,
        resources_drained=Mock(return_value=True),
        close=Mock(return_value=False),
    )
    sessions = {rid: session}
    requests = {rid: request}
    failed = [rid]
    transceiver = object.__new__(KvCacheTransceiverV2)

    with pytest.raises(RuntimeError, match="session close refused"):
        transceiver._close_failed_sessions(sessions, requests, failed)

    assert failed == [rid]
    assert request.state is initial_state
    assert sessions == {rid: session}
    assert requests == {rid: request}

    session.close.return_value = True
    failed = [rid]
    transceiver._close_failed_sessions(sessions, requests, failed)

    assert failed == [rid]
    assert request.state is not initial_state
    assert sessions == {}
    assert requests == {}


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("status", "is_completed", "has_failed", "wait_result", "mark_complete"),
    (
        (SessionStatus.CANCELLED, False, True, WaitResult.FAILED, False),
        (SessionStatus.TRANSFERRED, True, False, WaitResult.COMPLETED, True),
    ),
)
def test_send_terminal_session_is_retained_when_close_refuses(
    status: SessionStatus,
    is_completed: bool,
    has_failed: bool,
    wait_result: WaitResult,
    mark_complete: bool,
) -> None:
    rid = 96
    initial_state = object()
    request = SimpleNamespace(state=initial_state)
    session = SimpleNamespace(
        _enforce_physical_ownership=True,
        resources_drained=Mock(return_value=True),
        status=status,
        is_completed=Mock(return_value=is_completed),
        has_failed=Mock(return_value=has_failed),
        has_transferring_tasks=Mock(return_value=False),
        wait_complete=Mock(return_value=wait_result),
        close=Mock(return_value=False),
        disagg_request_id=rid,
    )
    transceiver = object.__new__(KvCacheTransceiverV2)
    transceiver._ever_had_send_session = True
    transceiver._ctx_need_tp_sync = False
    transceiver._ctx_need_pp_sync = False
    transceiver._send_sessions = {rid: session}
    transceiver._send_reqs = {rid: request}
    transceiver._ctx_consensus = Mock(side_effect=lambda rids: rids)
    transceiver._ctx_consensus_outcome = Mock(
        side_effect=lambda _rids, cancelled, failed, completed, locally_quiesced: (
            cancelled,
            [rid for rid in failed if rid not in set(cancelled)],
            [rid for rid in completed if rid not in set(cancelled) | set(failed)],
            locally_quiesced,
            set(),
        )
    )
    transceiver._transfer_worker = SimpleNamespace(sweep_stale_req_infos=Mock())

    with pytest.raises(RuntimeError, match="session close refused"):
        transceiver.check_context_transfer_status(None, mark_complete=mark_complete)

    assert request.state is initial_state
    assert transceiver._send_sessions == {rid: session}
    assert transceiver._send_reqs == {rid: request}

    session.close.return_value = True
    completed, failed = transceiver.check_context_transfer_status(None, mark_complete=mark_complete)

    assert failed == ([rid] if status == SessionStatus.CANCELLED else [])
    assert completed == ([rid] if mark_complete else [])
    if mark_complete:
        assert request.state is not initial_state
    else:
        assert request.state is initial_state
    assert transceiver._send_sessions == {}
    assert transceiver._send_reqs == {}


@pytest.mark.cpu_only
@pytest.mark.parametrize("peer_timeout", [False, True], ids=["local-only", "peer-timed-out"])
@pytest.mark.parametrize("committed_failure", [True, False], ids=["send-failed", "cancel-only"])
def test_send_poll_reports_a_failure_committed_before_cancellation(
    committed_failure: bool, peer_timeout: bool
) -> None:
    """A cancelled legacy send still reports the failure that committed first to accounting.

    A timeout that the ranks already agreed on keeps precedence over this rank's error.
    """
    rid = 97
    request = SimpleNamespace(state=object(), py_kv_transfer_committed_cause=None)
    session = SimpleNamespace(
        _enforce_physical_ownership=False,
        status=SessionStatus.CANCELLED,
        committed_failure=committed_failure,
        is_completed=Mock(return_value=False),
        has_failed=Mock(return_value=True),
        has_transferring_tasks=Mock(return_value=False),
        wait_complete=Mock(return_value=WaitResult.FAILED),
        close=Mock(return_value=True),
        disagg_request_id=rid,
    )
    transceiver = object.__new__(KvCacheTransceiverV2)
    transceiver._ever_had_send_session = True
    transceiver._ctx_need_tp_sync = False
    transceiver._ctx_need_pp_sync = False
    transceiver._send_sessions = {rid: session}
    transceiver._send_reqs = {rid: request}
    transceiver._ctx_consensus = Mock(side_effect=lambda rids: rids)

    def outcome(_rids, cancelled, failed, completed, locally_quiesced):
        """Settle as the vote does, marking a timeout one peer rank observed."""
        if peer_timeout:
            request.py_kv_transfer_committed_cause = "timeout"
        return (
            cancelled,
            [rid for rid in failed if rid not in set(cancelled)],
            [rid for rid in completed if rid not in set(cancelled) | set(failed)],
            locally_quiesced,
            set(failed) & set(locally_quiesced),
        )

    transceiver._ctx_consensus_outcome = Mock(side_effect=outcome)
    transceiver._transfer_worker = SimpleNamespace(sweep_stale_req_infos=Mock())

    status = transceiver.check_context_transfer_status(None)

    _, cancelled, failed, completed, _ = transceiver._ctx_consensus_outcome.call_args.args
    assert (cancelled, failed, completed) == ([rid], [rid] if committed_failure else [], [])
    assert request.py_kv_transfer_committed_cause == (
        "timeout" if peer_timeout else "error" if committed_failure else None
    )
    # Cancellation still wins the request's outcome.
    assert status.completed_request_ids == status.error_request_ids == []
    assert status.cancelled_request_ids == (rid,)
    assert status.backend_failed_request_ids == ((rid,) if committed_failure else ())
    assert transceiver._send_sessions == transceiver._send_reqs == {}


@pytest.mark.cpu_only
def test_gen_outcome_uses_peer_timeout_for_locally_completed_shard() -> None:
    rid = 90
    req = SimpleNamespace()
    tc = object.__new__(KvCacheTransceiverV2)
    tc._gen_need_sync = True
    tc._recv_sessions = {rid: SimpleNamespace(timed_out=False)}
    tc._recv_reqs = {rid: req}
    tc._gen_allgather = lambda local: [local, [[], [rid], [], [rid], [], [rid]]]

    assert tc._gen_consensus_outcome([rid], [], [], [rid], [rid]) == ([], [rid], [], set(), {rid})
    assert req.py_kv_transfer_timed_out


@pytest.mark.cpu_only
def test_completed_session_is_not_reported_retired_when_close_refuses() -> None:
    rid = 90
    initial_state = object()
    request = SimpleNamespace(
        state=initial_state,
        py_kv_cache_xfer_bytes=0,
        set_kv_cache_size=Mock(),
        set_kv_cache_transfer_local_size=Mock(),
    )
    session = SimpleNamespace(
        status=SessionStatus.TRANSFERRED,
        transfer_end_time=None,
        kv_cache_size_bytes=0,
        is_completed=Mock(return_value=True),
        has_failed=Mock(return_value=False),
        wait_complete=Mock(return_value=WaitResult.COMPLETED),
        kv_write_verified=Mock(return_value=True),
        close=Mock(return_value=False),
    )
    transceiver = object.__new__(KvCacheTransceiverV2)
    transceiver._init_receive_cancellation_state()
    transceiver._ever_had_recv_session = True
    transceiver._gen_need_sync = False
    transceiver._init_gen_idle_poll(False)
    # `rank` is read only when the timing-output env var is set, so leaving it out is a failure
    # that waits for whoever sets that variable process-wide.
    transceiver._mapping = SimpleNamespace(
        pp_size=1, enable_attention_dp=False, world_size=1, rank=0
    )
    transceiver._recv_sessions = {rid: session}
    transceiver._recv_reqs = {rid: request}
    transceiver._gen_allgather = Mock()
    transceiver._gen_consensus = Mock(side_effect=lambda rids: rids)
    transceiver._need_aux_transfer = Mock(return_value=False)
    transceiver._assert_disagg_history_declared = Mock()

    with pytest.raises(RuntimeError, match="session close refused"):
        transceiver.check_gen_transfer_status(None)

    assert request.state is initial_state
    assert transceiver._recv_sessions == {rid: session}
    assert transceiver._recv_reqs == {rid: request}

    session.close.return_value = True
    completed, failed, cancelled = transceiver.check_gen_transfer_status(None)

    assert (completed, failed, cancelled) == ([rid], [], [])
    assert request.state is not initial_state
    assert transceiver._recv_sessions == {}
    assert transceiver._recv_reqs == {}


@pytest.mark.cpu_only
def test_cancelled_session_close_refusal_fails_stop_after_consensus() -> None:
    rid = 92
    request = SimpleNamespace(state=object())
    session = SimpleNamespace(
        status=SessionStatus.CANCELLED,
        is_completed=Mock(return_value=False),
        has_failed=Mock(return_value=True),
        wait_complete=Mock(return_value=WaitResult.FAILED),
        close=Mock(return_value=False),
    )
    transceiver = object.__new__(KvCacheTransceiverV2)
    transceiver._init_receive_cancellation_state()
    transceiver._ever_had_recv_session = True
    transceiver._gen_need_sync = False
    transceiver._init_gen_idle_poll(False)
    transceiver._recv_sessions = {rid: session}
    transceiver._recv_reqs = {rid: request}
    transceiver._gen_allgather = Mock()
    transceiver._gen_consensus = Mock(side_effect=lambda rids: rids)

    with pytest.raises(RuntimeError, match="session close refused"):
        transceiver.check_gen_transfer_status(None)

    assert transceiver._recv_sessions == {rid: session}
    assert transceiver._recv_reqs == {rid: request}

    session.close.return_value = True
    completed, failed, cancelled = transceiver.check_gen_transfer_status(None)

    assert completed == []
    assert failed == []
    assert cancelled == [request]
    assert transceiver._recv_sessions == {}
    assert transceiver._recv_reqs == {}


@pytest.mark.cpu_only
def test_collect_done_waits_for_physical_drain() -> None:
    rid = 84
    drained = False
    session = SimpleNamespace(
        _enforce_physical_ownership=True,
        is_completed=Mock(return_value=False),
        has_failed=Mock(return_value=True),
        resources_drained=lambda: drained,
    )
    transceiver = object.__new__(KvCacheTransceiverV2)

    assert transceiver._collect_done({rid: session}, {rid: object()}) == ([], [])

    drained = True
    assert transceiver._collect_done({rid: session}, {rid: object()}) == ([], [rid])


@pytest.mark.cpu_only
def test_shutdown_refuses_to_drop_active_receive_owner() -> None:
    rid = 85
    session = SimpleNamespace(
        _enforce_physical_ownership=True,
        resources_drained=Mock(return_value=False),
        close=Mock(return_value=True),
    )
    transceiver = object.__new__(KvCacheTransceiverV2)
    transceiver._init_receive_cancellation_state()
    transceiver._shutdown_complete = False
    transceiver._wait_reqs = {}
    transceiver._send_sessions = {}
    transceiver._send_reqs = {}
    transceiver._recv_sessions = {rid: session}
    transceiver._recv_reqs = {rid: object()}
    transceiver._transfer_worker = SimpleNamespace(request_shutdown=Mock(), shutdown=Mock())

    with pytest.raises(RuntimeError, match="physical resources remain active"):
        transceiver.shutdown()

    assert not transceiver._shutdown_complete
    assert transceiver._recv_sessions[rid] is session
    transceiver._transfer_worker.request_shutdown.assert_called_once_with()
    session.close.assert_not_called()
    transceiver._transfer_worker.shutdown.assert_not_called()

    session.resources_drained.return_value = True
    transceiver.shutdown()

    assert transceiver._shutdown_complete
    assert transceiver._recv_sessions == {}
    session.close.assert_called_once_with()
    transceiver._transfer_worker.shutdown.assert_called_once_with()


@pytest.mark.cpu_only
def test_shutdown_fails_stop_when_receive_close_refuses_after_preflight() -> None:
    rid = 93
    send_session = SimpleNamespace(close=Mock(return_value=None))
    recv_session = SimpleNamespace(
        _enforce_physical_ownership=True,
        resources_drained=Mock(return_value=True),
        close=Mock(return_value=False),
    )
    transceiver = object.__new__(KvCacheTransceiverV2)
    transceiver._init_receive_cancellation_state()
    transceiver._shutdown_complete = False
    transceiver._send_sessions = {rid + 1: send_session}
    transceiver._send_reqs = {rid + 1: object()}
    transceiver._recv_sessions = {rid: recv_session}
    transceiver._recv_reqs = {rid: object()}
    transceiver._transfer_worker = SimpleNamespace(request_shutdown=Mock(), shutdown=Mock())

    with pytest.raises(RuntimeError, match="session close refused"):
        transceiver.shutdown()

    assert not transceiver._shutdown_complete
    assert transceiver._recv_sessions == {rid: recv_session}
    assert transceiver._send_sessions == {rid + 1: send_session}
    send_session.close.assert_not_called()
    transceiver._transfer_worker.shutdown.assert_not_called()

    recv_session.close.return_value = True
    transceiver.shutdown()

    assert transceiver._shutdown_complete
    assert transceiver._recv_sessions == {}
    assert transceiver._send_sessions == {}
    send_session.close.assert_called_once_with()
    transceiver._transfer_worker.shutdown.assert_called_once_with()


@pytest.mark.cpu_only
def test_concurrent_shutdown_is_serialized() -> None:
    entered = threading.Event()
    release = threading.Event()
    lock_events: queue.Queue[str] = queue.Queue()
    thread_results: queue.Queue[Exception | None] = queue.Queue()
    call_count = 0

    def worker_shutdown() -> None:
        nonlocal call_count
        call_count += 1
        entered.set()
        assert release.wait(timeout=10)

    transceiver = object.__new__(KvCacheTransceiverV2)
    transceiver._init_receive_cancellation_state()
    transceiver._shutdown_complete = False
    shutdown_lock = _TrackingLock(lock_events)
    transceiver._shutdown_lock = shutdown_lock
    transceiver._send_sessions = {}
    transceiver._send_reqs = {}
    transceiver._recv_sessions = {}
    transceiver._recv_reqs = {}
    transceiver._transfer_worker = SimpleNamespace(
        request_shutdown=Mock(), shutdown=worker_shutdown
    )

    first = _start_checked_thread(transceiver.shutdown, thread_results)
    assert entered.wait(timeout=10)

    def second_shutdown() -> None:
        shutdown_lock.tracked_thread_id = threading.get_ident()
        transceiver.shutdown()

    second = _start_checked_thread(second_shutdown, thread_results)
    assert lock_events.get(timeout=10) == "blocked"
    assert call_count == 1

    release.set()
    first.join(timeout=10)
    second.join(timeout=10)
    assert not first.is_alive()
    assert not second.is_alive()
    _raise_thread_errors(thread_results, expected=2)
    assert transceiver._shutdown_complete
    assert call_count == 1


def _make_owned_sender() -> transfer_mod.Sender:
    sender = object.__new__(transfer_mod.Sender)
    sender._enforce_physical_ownership = True
    sender._sessions_lock, sender._sessions = threading.Lock(), {}
    sender._peer_requests_lock = threading.Lock()
    sender._peer_requests = {}
    sender._peer_requests_timestamps = {}
    sender._pre_cancelled_rids = {}
    sender._retired_rids = {}
    sender._shutdown = sender._shutdown_requested = False
    sender._ownership_poisoned, sender._ownership_poison_lock = None, threading.Lock()
    sender._loaded_remote_agents_lock, sender._loaded_remote_agents = threading.Lock(), set()
    sender._deferred_remote_agents = {}
    sender._peer_kv_bindings = transfer_mod.PeerBindingRefresh()
    sender._instance_rank = 0
    sender._num_threads = 1
    sender._pending_settlements = [{}]
    sender._pending_session_quiescence = set()
    sender._routed_cancels = {}
    sender._expired_publication_fences = {}
    sender._expired_bounce_requests = {}
    sender._send_task_queues = [queue.Queue()]
    return sender


def _make_legacy_sender(*, instance_rank: int = 0) -> transfer_mod.Sender:
    """A non-owned CTX sender that resolves peer rank ``r`` to endpoint ``str(r)``."""
    sender = _make_owned_sender()
    sender._enforce_physical_ownership = False
    sender._instance_rank = instance_rank
    sender._registrar = SimpleNamespace(
        get_peer_rank_info=lambda _name, rank: SimpleNamespace(self_endpoint=str(rank))
    )
    return sender


@pytest.mark.cpu_only
@pytest.mark.parametrize("diagnostics_enabled", [False, True])
@pytest.mark.parametrize("perf_enabled", [False, True])
def test_kv_payload_snapshot_is_shared_and_survives_same_peer_redispatch(
    monkeypatch: pytest.MonkeyPatch,
    diagnostics_enabled: bool,
    perf_enabled: bool,
) -> None:
    rid = 108
    peer_rank = 2
    sender = _make_owned_sender()
    sender._enforce_physical_ownership = False
    sender._device_id = 0
    sender._agent = SimpleNamespace(
        submit_transfer_requests=Mock(return_value=SimpleNamespace(wait=Mock(return_value=True)))
    )
    sender._num_threads = 1
    sender._send_task_queues = [queue.Queue()]
    sender._thread_local = threading.local()
    peer_info = SimpleNamespace(
        instance_name="gen",
        instance_rank=peer_rank,
        self_endpoint="receiver",
        cp_size=1,
        dp_rank=0,
        device_id=0,
    )
    extractor = Mock()
    # The write descriptor groups its fragments by the memory type of each side's pool.
    extractor.page_table = SimpleNamespace(
        tokens_per_block=1,
        layer_groups=[
            SimpleNamespace(
                kind=CacheKind.PAGED, pool_group_idx=0, pool_views=[SimpleNamespace(pool_idx=0)]
            )
        ],
        pool_groups=[SimpleNamespace(pools=[SimpleNamespace(memory_type="VRAM")])],
    )
    regions = SimpleNamespace(
        src=SimpleNamespace(
            memory=SimpleNamespace(ptrs=np.array([0x1000, 0x2000]), bytes_per_region=0x100)
        ),
        dst=SimpleNamespace(memory=SimpleNamespace(ptrs=np.array([0x3000, 0x4000]))),
    )
    sender._registrar = SimpleNamespace(
        self_rank_info=SimpleNamespace(instance_name="ctx", instance_rank=0, cp_size=1, dkv_size=1),
        get_peer_rank_info=Mock(return_value=peer_info),
        get_peer_overlap=Mock(return_value=SimpleNamespace(ranks=[peer_rank])),
        self_extractor=extractor,
        peer_extractor=Mock(return_value=extractor),
        get_pool_mapping=Mock(return_value={(0, 0): (0, 0)}),
        should_send_pool=Mock(return_value=True),
        get_kv_map=Mock(return_value=SimpleNamespace(map=Mock(return_value=regions))),
    )
    sizes = Mock(size=2)
    sizes.sum.return_value = 0x180
    next_sizes = Mock(size=2)
    next_sizes.sum.return_value = 0x300
    monkeypatch.setattr(transfer_mod.np, "repeat", Mock(side_effect=[sizes, next_sizes]))
    monkeypatch.setattr(transfer_mod.perf_log_manager, "_perf_enabled", perf_enabled)
    perf_log = Mock()
    monkeypatch.setattr(transfer_mod.perf_log_manager, "log_task_perf", perf_log)
    monkeypatch.setattr(
        transfer_mod.disagg_diagnostics,
        "DISAGG_TRANSFER_DIAGNOSTICS_ENABLED",
        diagnostics_enabled,
    )
    emit_event = Mock()
    monkeypatch.setattr(transfer_mod.disagg_diagnostics, "emit_event", emit_event)
    dealer = Mock()
    sender._get_result_dealer = Mock(return_value=dealer)
    task = transfer_mod.KVSendTask(
        _sole_piece([np.array([0, 1])], tokens=2),
        DisaggregatedParams(disagg_request_id=rid),
        slice_id=0,
        prompt_len=2,
    )
    assert (task._perf_timer is not None) == perf_enabled
    session = SimpleNamespace(
        kv_tasks=[task],
        lock=threading.Lock(),
        status=SessionStatus.READY,
        set_exception=Mock(),
        _closed=False,
        _routed_cancelled=False,
        has_failed=lambda: False,
        transfer_end_time=None,
    )
    sender._sessions = {rid: session}
    req_info = transfer_mod.RecvReqInfo(
        sender_req_id=rid,
        instance_name="gen",
        instance_rank=peer_rank,
        block_ids_per_layer_groups=[np.array([2, 3])],
        unique_rid=rid,
        slice_id=0,
    )
    write_meta = sender._build_kv_write_meta(task, req_info)
    req_info.slice_id = 1
    req_info.kv_binding_version = 1
    next_meta = sender._build_kv_write_meta(task, req_info)
    assert (write_meta.kv_binding_version, next_meta.kv_binding_version) == (0, 1)
    measured = perf_enabled or diagnostics_enabled
    assert write_meta.transfer_bytes == (0x180 if measured else None)
    assert next_meta.transfer_bytes == (0x300 if measured else None)
    if perf_enabled:
        assert task._perf_timer.get_transfer_size(peer_rank) == 0x300
        assert task._perf_timer.get_transfer_entry_count(peer_rank) == 2
    monkeypatch.setattr(transfer_mod.Sender, "_make_agent_request", Mock(return_value=Mock()))
    monkeypatch.setattr(
        transfer_mod.tensorrt_llm.bindings,
        "global_steady_clock_now",
        lambda: 0,
    )
    monkeypatch.setattr(transfer_mod.torch.cuda, "set_device", Mock())
    monkeypatch.setattr(transfer_mod.cudart, "cudaSetDevice", Mock())
    monkeypatch.setattr(transfer_mod, "CUASSERT", Mock())

    sender._enqueue(write_meta)
    sender._send_task_queues[0].put(None)
    sender._process_task_queue(0)

    result = transfer_mod._KV_RESULT_FRAME.unpack(dealer.send.call_args.args[0][1])
    # Successful wire reports attest the completed descriptor's bytes even
    # when neither diagnostics nor performance logging is enabled.
    assert result[5] == 0x180
    assert sizes.sum.call_count == 1 + int(measured)
    assert next_sizes.sum.call_count == int(measured)
    assert task.status == transfer_mod.TaskStatus.TRANSFERRED
    assert perf_log.call_count == int(perf_enabled)
    if diagnostics_enabled:
        assert [call.args[0] for call in emit_event.call_args_list] == [
            "ctx_transfer_queued",
            "ctx_worker_dequeued",
            "ctx_backend_submit_start",
            "ctx_backend_submitted",
            "ctx_backend_complete",
        ]
        for call in emit_event.call_args_list:
            assert call.kwargs["transfer_bytes"] == 0x180
            assert call.kwargs["receiver_slice_id"] == 0
        assert emit_event.call_args_list[2].kwargs["transfer_entries"] == 2
    else:
        emit_event.assert_not_called()


@pytest.mark.cpu_only
def test_diagnostics_only_payload_size_failure_is_nonfatal() -> None:
    sizes = Mock(size=2)
    sizes.sum.side_effect = RuntimeError("diagnostic payload inspection failed")

    assert transfer_mod._capture_transfer_bytes(sizes, None, 2) is None
    sizes.sum.assert_called_once_with()


@pytest.mark.cpu_only
@pytest.mark.parametrize("has_payload", [False, True])
@pytest.mark.parametrize("canonical_request_id", [None, 109])
def test_sender_event_helper_skips_empty_payload_and_isolates_sink_failures(
    monkeypatch: pytest.MonkeyPatch, has_payload: bool, canonical_request_id: int | None
) -> None:
    sender = _make_owned_sender()
    sender._num_threads = 1
    sender._send_task_queues = [queue.Queue()]
    sender._registrar = SimpleNamespace(self_rank_info=Mock())
    emit_event = Mock(side_effect=RuntimeError("diagnostic sink failed"))
    monkeypatch.setattr(transfer_mod.disagg_diagnostics, "emit_event", emit_event)
    monkeypatch.setattr(
        transfer_mod.disagg_diagnostics, "DISAGG_TRANSFER_DIAGNOSTICS_ENABLED", True
    )
    write_meta = transfer_mod.WriteMeta(
        task=SimpleNamespace(_params=DisaggregatedParams(disagg_request_id=canonical_request_id)),
        expected_transfers=1,
        peer_name="gen2",
        peer_rank=2,
        peer_endpoint="receiver",
        unique_rid=109,
        src_ptrs=np.array([0x1000] if has_payload else [], dtype=np.int64),
        dst_ptrs=np.array([0x2000] if has_payload else [], dtype=np.int64),
        sizes=np.array([0x100] if has_payload else [], dtype=np.int64),
        transfer_bytes=0x100 if has_payload else 0,
    )

    sender._enqueue(write_meta)

    assert sender._send_task_queues[0].get_nowait() is write_meta
    assert emit_event.call_count == int(has_payload)
    if has_payload:
        assert emit_event.call_args.kwargs["request_id"] == 109
        assert emit_event.call_args.kwargs["request_id_scope"] == (
            "run" if canonical_request_id is not None else "process"
        )


@pytest.mark.cpu_only
@pytest.mark.parametrize("request_id_scope", ["run", "process", "unknown"])
def test_writer_result_correlation_uses_session_provenance_not_wire_id(
    monkeypatch: pytest.MonkeyPatch, request_id_scope: str
) -> None:
    rid = 109
    session = (
        None
        if request_id_scope == "unknown"
        else SimpleNamespace(
            _base_args=SimpleNamespace(
                params=DisaggregatedParams(
                    disagg_request_id=rid if request_id_scope == "run" else None
                )
            ),
            _closed=False,
            process_kv_agent_result=Mock(),
        )
    )
    receiver = object.__new__(Receiver)
    receiver._get_session = Mock(return_value=session)
    receiver._registrar = SimpleNamespace(self_rank_info=Mock())
    emit_event = Mock()
    monkeypatch.setattr(transfer_mod.disagg_diagnostics, "emit_event", emit_event)
    monkeypatch.setattr(
        transfer_mod.disagg_diagnostics, "DISAGG_TRANSFER_DIAGNOSTICS_ENABLED", True
    )
    message = transfer_mod._make_kv_result_msg(
        2,
        rid,
        0,
        True,
        AgentResult.SUCCESS,
        kv_result_report_token=_KV_RESULT_REPORT_TOKEN,
        transfer_size=256,
    )
    wire_message = tuple(message)

    receiver._process_kv_agent_result(b"sender", message)

    receiver._get_session.assert_called_once_with(rid)
    assert tuple(message) == wire_message
    assert emit_event.call_args.args == ("gen_writer_result_received",)
    assert emit_event.call_args.kwargs["request_id"] == rid
    assert emit_event.call_args.kwargs["request_id_scope"] == request_id_scope
    if session is not None:
        session.process_kv_agent_result.assert_called_once_with(
            2,
            0,
            True,
            AgentResult.SUCCESS,
            _KV_RESULT_REPORT_TOKEN,
            transfer_size=256,
        )


@pytest.mark.cpu_only
def test_pre_cancelled_sender_settles_saved_generation_first_request(monkeypatch) -> None:
    rid = 97
    sender = _make_owned_sender()
    sender._peer_requests_lock = threading.Lock()
    info = transfer_mod.RecvReqInfo(
        sender_req_id=18,
        instance_name="gen",
        instance_rank=2,
        block_ids_per_layer_groups=[],
        unique_rid=rid,
        slice_id=0,
    )
    sender._peer_requests = {rid: {info.instance_rank: info}}
    sender._pre_cancelled_rids = {rid: True}
    sender._instance_rank = 5
    sender._num_threads = 1
    sender._send_task_queues = [queue.Queue()]
    sender._registrar = SimpleNamespace(
        get_peer_rank_info=Mock(return_value=SimpleNamespace(self_endpoint="receiver"))
    )
    make_result = Mock(return_value=[MessageType.KV_AGENT_RESULT, b"failed"])
    monkeypatch.setattr(transfer_mod, "_make_kv_result_msg", make_result)
    session = SimpleNamespace(
        disagg_request_id=rid,
        _need_aux=True,
        _enforce_physical_ownership=True,
        lock=threading.Lock(),
        has_failed=Mock(return_value=True),
        resources_drained=Mock(return_value=True),
        cancel_local=Mock(return_value=True),
        _claim_unsubmitted_aux_failure=Mock(return_value=True),
    )
    dealer = Mock()
    sender._get_or_connect_thread_dealer = Mock(return_value=dealer)

    sender.setup_session(session)

    assert sender._sessions == {rid: session}
    assert sender._pre_cancelled_rids == {rid: True}
    session.cancel_local.assert_called_once_with(by_peer=True, report_unsubmitted_aux=False)
    session._claim_unsubmitted_aux_failure.assert_not_called()
    make_result.assert_not_called()
    marker = sender._send_task_queues[0].get_nowait()
    assert marker == transfer_mod._SessionQuiescence(rid, 2, "receiver")
    assert sender._send_session_quiesced(marker)
    dealer.try_send.assert_called_once_with([MessageType.SESSION_QUIESCED, b"5", b"97"])
    assert not sender._pending_session_quiescence
    assert sender._send_task_queues[0].empty()


@pytest.mark.cpu_only
@pytest.mark.parametrize("failed", [False, True])
def test_legacy_cancel_ack_outlives_parked_adp_routes_and_stays_rank_local(failed) -> None:
    rid = 97
    receiver = _ReceiverProbe()
    receiver._enforce_physical_ownership = False
    receiver._registrar = Mock()
    rx = _make_rx_session(receiver, rid)
    rx.receive(_sole_piece())
    _publish_report_tokens(rx, ranks=(0, 1))
    rx._aux_expected_writers = 1
    rx._kv_tasks[0].expected_transfers = 2 if failed else 1

    other_receiver = _ReceiverProbe()
    other_receiver._enforce_physical_ownership = False
    other = _make_rx_session(other_receiver, rid)
    other.receive(_sole_piece())
    _publish_report_tokens(other, ranks=(0, 1))

    sender = _make_legacy_sender(instance_rank=1)
    sender._peer_requests[rid] = {
        rank: SimpleNamespace(context_first=False, instance_rank=rank) for rank in (0, 1)
    }
    sender._peer_requests_timestamps[rid] = time.monotonic() - sender._STALE_REQ_INFO_TTL_S - 1
    sender.sweep_stale_req_infos()
    assert rid not in sender._peer_requests

    def deliver(message):
        assert message == [MessageType.SESSION_QUIESCED, b"1", b"97"]
        rx.process_session_quiesced(1)
        return True

    dealer = Mock()
    dealer.try_send.side_effect = deliver
    sender._get_or_connect_thread_dealer = Mock(return_value=dealer)
    if failed:
        rx.process_kv_agent_result(0, 0, True, AgentResult.FAILED, _KV_RESULT_REPORT_TOKEN)
        rx.process_aux_agent_result(0, AgentResult.FAILED)
        rx.notify_cancel()
        assert rx.failed_receive_awaits_writers()
    else:
        assert rx.cancel()
    sender._handle_cancel_session([MessageType.CANCEL_SESSION, b"97", b"gen", b"0"])
    assert sender._send_session_quiesced(sender._send_task_queues[0].get_nowait())
    sender._get_or_connect_thread_dealer.assert_called_once_with("0")
    assert not other.committed_failure
    if not failed:
        assert not rx.resources_drained()
        rx.process_kv_agent_result(0, 0, True, AgentResult.SUCCESS, _KV_RESULT_REPORT_TOKEN)
        assert not rx.resources_drained()
        rx.process_aux_agent_result(0, AgentResult.SUCCESS)
    assert rx.resources_drained()
    assert not rx.failed_receive_awaits_writers()
    assert rx.committed_failure is failed
    assert not rx.kv_write_verified()


@pytest.mark.cpu_only
@pytest.mark.parametrize("aux", [False, True])
def test_legacy_routed_cancel_drains_admitted_writes_and_fences_late_writes(aux) -> None:
    rid = 107
    sender = _make_legacy_sender()
    dealer = Mock()
    sender._get_or_connect_thread_dealer = Mock(return_value=dealer)
    params = DisaggregatedParams(disagg_request_id=rid)
    session = transfer_mod.TxSession(rid, params, sender, prompt_embeds_digest=None)
    task = transfer_mod.SendTaskBase(params)
    if aux:
        session.aux_task = task
    else:
        session.kv_tasks.append(task)
    task.status = transfer_mod.TaskStatus.TRANSFERRING
    request = SimpleNamespace(op=transfer_mod.TransferOp.WRITE, remote_name="gen", dst_descs=[])
    cancel = [MessageType.CANCEL_SESSION, b"107", b"gen", b"1"]

    def wait_for_write():
        sender._shutdown_requested = True
        sender._handle_cancel_session(cancel)
        marker = sender._send_task_queues[0].get_nowait()
        assert not sender._send_session_quiesced(marker)
        assert not session.close()
        dealer.try_send.assert_not_called()
        sender._send_task_queues[0].put(marker)
        return True

    sender._agent = Mock()
    sender._agent.submit_transfer_requests.return_value.wait.side_effect = wait_for_write
    assert sender._submit_transfer(task, 0, request, session=session) == (True, None)
    assert sender._send_session_quiesced(sender._send_task_queues[0].get_nowait())
    dealer.try_send.assert_called_once_with([MessageType.SESSION_QUIESCED, b"0", b"107"])

    with pytest.raises(transfer_mod._TransferNotSubmittedError):
        sender._submit_transfer(task, 1, request, session=session)
    sender._agent.submit_transfer_requests.assert_called_once_with(request)
    assert session.close()
    sender._retired_rids[rid] = time.monotonic() - sender._RETIRED_SESSION_TTL_S - 1
    sender.sweep_stale_req_infos()
    assert rid not in sender._routed_cancels
    assert rid not in sender._pre_cancelled_rids


@pytest.mark.cpu_only
def test_routed_cancel_acknowledges_only_after_local_drain() -> None:
    rid, peer_rank = 109, 1
    sender = _make_legacy_sender()
    endpoint = "tcp://127.0.0.1:1234"
    dealer = Mock()
    sender._thread_local = threading.local()
    sender._thread_local.dealers = {endpoint: dealer}
    sender._registrar = SimpleNamespace(
        get_peer_rank_info=lambda _name, _rank: SimpleNamespace(self_endpoint=endpoint)
    )
    params = DisaggregatedParams(disagg_request_id=rid)
    session = transfer_mod.TxSession(rid, params, sender, prompt_embeds_digest=None)
    task = transfer_mod.SendTaskBase(params)
    task._native_inflight = 1
    session.kv_tasks.append(task)
    sender._handle_cancel_session([MessageType.CANCEL_SESSION, b"109", b"gen", b"1"])
    marker = sender._send_task_queues[0].get_nowait()
    assert not sender._send_session_quiesced(marker)
    assert sender._pending_session_quiescence == {marker}

    task._native_inflight = 0
    pending = Mock(write_meta=Mock(unique_rid=rid, peer_rank=peer_rank))
    sender._pending_settlements[0][(task, peer_rank)] = pending
    assert not sender._send_session_quiesced(marker)
    sender._pending_settlements[0].clear()
    other = transfer_mod.SendTaskBase(DisaggregatedParams(disagg_request_id=rid + 1))
    sender._unreleased_statuses = [
        (Mock(), other, peer_rank, threading.Event()),
        (Mock(), task, peer_rank + 1, threading.Event()),
        (Mock(), task, peer_rank, threading.Event()),
    ]
    assert not sender._send_session_quiesced(marker)
    sender._unreleased_statuses.pop()

    dealer.try_send.assert_not_called()
    dealer.try_send.return_value = False
    assert sender._send_session_quiesced(marker)
    assert not sender._pending_session_quiescence
    assert rid in sender._pre_cancelled_rids
    assert sender._send_task_queues[0].get_nowait() == (endpoint, dealer.try_send.call_args.args[0])
    dealer.try_send.assert_called_once_with(
        [MessageType.SESSION_QUIESCED, str(sender._instance_rank).encode("ascii"), b"109"]
    )
    dealer.stop.assert_not_called()


@pytest.mark.cpu_only
@pytest.mark.parametrize("retired", [False, True])
def test_routed_cancel_preserves_fence_during_ack_registration(retired) -> None:
    rid = 111
    sender = _make_owned_sender()
    sender._enforce_physical_ownership = False
    sender._context_first_ownership = True
    if retired:
        sender._retired_rids[rid] = time.monotonic() - sender._RETIRED_SESSION_TTL_S - 1

    def get_peer_rank_info(_name, _rank):
        sender.sweep_stale_req_infos()
        return SimpleNamespace(self_endpoint="receiver")

    sender._registrar = SimpleNamespace(get_peer_rank_info=get_peer_rank_info)
    dealer = Mock()
    sender._get_or_connect_thread_dealer = Mock(return_value=dealer)
    sender._handle_cancel_session([MessageType.CANCEL_SESSION, b"111", b"gen", b"1"])
    params = DisaggregatedParams(
        disagg_request_id=rid, schedule_style=DisaggScheduleStyle.GENERATION_FIRST
    )
    session = transfer_mod.TxSession(rid, params, sender, prompt_embeds_digest=None)

    assert session.has_failed()
    assert sender._send_session_quiesced(sender._send_task_queues[0].get_nowait())
    dealer.try_send.assert_called_once_with([MessageType.SESSION_QUIESCED, b"0", b"111"])
    assert not sender._pending_session_quiescence


@pytest.mark.cpu_only
def test_bounce_adp_success_closes_after_the_selected_group_finishes():
    rid = 119
    receiver = _make_bounce_receiver_probe()
    session = RxSession(
        request_id=rid,
        params=DisaggregatedParams(
            disagg_request_id=rid, schedule_style=DisaggScheduleStyle.GENERATION_FIRST
        ),
        receiver=receiver,
        prompt_embeds_digest=None,
    )
    session.receive(_sole_piece())
    _publish_report_tokens(session, ranks=(0, 1))
    session._kv_tasks[0].expected_transfers = 1
    session._aux_expected_writers = 1
    session.process_kv_agent_result(0, 0, True, AgentResult.SUCCESS, _KV_RESULT_REPORT_TOKEN)
    session.process_aux_agent_result(0, AgentResult.SUCCESS)

    assert session.is_completed()
    transceiver = object.__new__(KvCacheTransceiverV2)
    transceiver._close_session_or_raise(session, rid, "completed")
    slot = _OneSlotAllocator(rid)
    slot.apply_reuse_decision(session._closed)
    assert slot.is_reusable


@pytest.mark.cpu_only
@pytest.mark.parametrize("evict_route", [False, True])
def test_bounce_cancel_settles_parked_write_with_original_token(evict_route):
    rid = 121
    receiver = _make_bounce_receiver_probe()
    session = _make_rx_session(receiver, rid)
    session.receive(_sole_piece())
    _publish_report_tokens(session, ranks=(0, 1) if evict_route else (1,))
    receiver._get_session = lambda _: session
    sender = _make_legacy_sender(instance_rank=1)
    info = transfer_mod.RecvReqInfo(
        rid,
        "gen",
        0,
        [],
        rid,
        wants_no_submission_result=True,
        kv_result_report_token=_KV_RESULT_REPORT_TOKEN,
    )
    sender._add_req_info(rid, 0, info)
    if evict_route:
        sender._peer_requests_timestamps[rid] -= sender._STALE_REQ_INFO_TTL_S + 1
        sender.sweep_stale_req_infos()
        assert rid not in sender._peer_requests
        endpoint, evidence = sender._send_task_queues[0].get_nowait()
        assert endpoint == "0"
        assert not transfer_mod._KV_RESULT_FRAME.unpack(evidence[1])[3]
        # Simulate the early evidence getting lost before the cancellation reaches this peer.

    assert session.cancel()
    message = [MessageType.CANCEL_SESSION, str(rid).encode()]
    if evict_route:
        message.extend([b"gen", b"0"])
    sender._handle_cancel_session(message)
    if evict_route:
        marker = sender._send_task_queues[0].get_nowait()
        assert isinstance(marker, transfer_mod._SessionQuiescence)
    endpoint, evidence = sender._send_task_queues[0].get_nowait()
    assert endpoint == "0"
    assert (
        transfer_mod._KV_RESULT_FRAME.unpack(evidence[1])[4]
        == (transfer_mod._AGENT_RESULT_CODE[AgentResult.NOT_SUBMITTED])
    )
    if not evict_route:
        # A routed retry still sees the parked publication as well as its saved result.
        sender._handle_cancel_session([*message, b"gen", b"0"])
        tasks = sender._send_task_queues[0]
        assert isinstance(tasks.get_nowait(), transfer_mod._SessionQuiescence)
        assert tasks.get_nowait() == (endpoint, evidence)
        assert tasks.empty()
    Receiver._process_kv_agent_result(receiver, b"", evidence)
    if evict_route:
        assert not session.close()
        session.process_kv_agent_result(0, 0, True, AgentResult.SUCCESS, _KV_RESULT_REPORT_TOKEN)
    assert session.close()


@pytest.mark.cpu_only
def test_unclaimed_routed_cancel_reclaims_extra_state_but_keeps_the_fence(monkeypatch):
    sender = _make_legacy_sender()
    sender._get_or_connect_thread_dealer = Mock(return_value=Mock())
    now = time.monotonic()
    monkeypatch.setattr(transfer_mod.time, "monotonic", lambda: now)
    for rid in range(5):
        sender._handle_cancel_session([MessageType.CANCEL_SESSION, str(rid).encode(), b"gen", b"0"])
        assert sender._send_session_quiesced(sender._send_task_queues[0].get_nowait())

    now += sender._RETIRED_SESSION_TTL_S + 1
    sender.sweep_stale_req_infos()
    assert not sender._routed_cancels
    assert set(sender._pre_cancelled_rids) == set(range(5))
    session = transfer_mod.TxSession(
        4, DisaggregatedParams(disagg_request_id=4), sender, prompt_embeds_digest=None
    )
    assert session.has_failed()


def _make_bounce_ctx_sender() -> transfer_mod.Sender:
    sender = _make_owned_sender()
    sender._enforce_physical_ownership = False
    sender._device_id = 0
    sender._registrar = SimpleNamespace(
        get_peer_rank_info=lambda _name, rank: SimpleNamespace(self_endpoint=str(rank), dp_rank=0),
        get_peer_overlap=lambda _peer, _dp_rank: SimpleNamespace(ranks=[0]),
    )
    sender.dispatch_task = Mock()
    return sender


def _make_bounce_ctx(
    rid: int, *, aux: bool = False, ranks: tuple[int, ...] = (0,)
) -> tuple[transfer_mod.Sender, transfer_mod.TxSession]:
    """A bounce CTX sender holding ``rid``'s publications, and ``rid``'s TxSession.

    ``aux`` publishes an auxiliary slot and makes the request generation-first.
    """
    sender = _make_bounce_ctx_sender()
    for rank in ranks:
        sender._add_req_info(rid, rank, _bounce_publication(rid, rank=rank, aux=aux))
    params = DisaggregatedParams(disagg_request_id=rid)
    if aux:
        params.schedule_style = DisaggScheduleStyle.GENERATION_FIRST
    return sender, transfer_mod.TxSession(rid, params, sender, prompt_embeds_digest=None)


def _capture_bounce_results(sender: transfer_mod.Sender, monkeypatch) -> Mock:
    """Send every CTX result through one dealer and build opaque agent requests."""
    dealer = Mock()
    sender._get_result_dealer = Mock(return_value=dealer)
    monkeypatch.setattr(transfer_mod.Sender, "_make_agent_request", lambda *_a, **_k: object())
    return dealer


def _bounce_kv_write_meta(ctx, rid, peer, *, is_last=True, expected_transfers=2):
    return SimpleNamespace(
        src_ptrs=np.zeros(1),
        dst_ptrs=np.zeros(1),
        sizes=np.ones(1, dtype=np.int64),
        task=ctx.kv_tasks[0],
        unique_rid=rid,
        slice_id=0,
        receiver_slice_id=0,
        peer_rank=peer,
        peer_endpoint=str(peer),
        is_last_slice=is_last,
        kv_result_report_token=_KV_RESULT_REPORT_TOKEN,
        requires_destination_drain=True,
        sleep_aware=False,
        agent_generation=0,
        expected_transfers=expected_transfers,
    )


def _bounce_aux_write_meta(aux_task, rid):
    return SimpleNamespace(
        task=aux_task,
        unique_rid=rid,
        peer_rank=0,
        peer_endpoint="0",
        src_ptrs=np.zeros(1),
        agent_generation=0,
        expected_transfers=1,
        meta_type=transfer_mod.WriteMetaType.AUX,
        kv_result_report_token=_KV_RESULT_REPORT_TOKEN,
    )


def _closes_reusably(session: RxSession, rid: int) -> bool:
    """Whether ``session.close()`` lets the caller release its slot."""
    slot = _OneSlotAllocator(rid)
    slot.apply_reuse_decision(session.close())
    return slot.is_reusable


def _bounce_publication(rid: int, *, rank: int = 0, aux: bool = False) -> transfer_mod.RecvReqInfo:
    return transfer_mod.RecvReqInfo(
        sender_req_id=rid,
        instance_name="gen",
        instance_rank=rank,
        block_ids_per_layer_groups=[],
        unique_rid=rid,
        aux_slot=0 if aux else None,
        slice_id=0,
        wants_no_submission_result=True,
        kv_result_report_token=_KV_RESULT_REPORT_TOKEN,
    )


def _make_one_writer_bounce_rx(rid: int, *, aux: bool) -> tuple[_ReceiverProbe, RxSession]:
    receiver = _make_bounce_receiver_probe()
    schedule_style = (
        DisaggScheduleStyle.GENERATION_FIRST if aux else DisaggScheduleStyle.CONTEXT_FIRST
    )
    session = RxSession(
        request_id=rid,
        params=DisaggregatedParams(disagg_request_id=rid, schedule_style=schedule_style),
        receiver=receiver,
        prompt_embeds_digest=None,
    )
    session.receive(_sole_piece())
    _publish_report_tokens(session, ranks=(0,))
    session._kv_tasks[0].expected_transfers = 1
    session._aux_expected_writers = 1 if aux else 0
    receiver._get_session = lambda _: session
    return receiver, session


def _deliver_ctx_evidence(sender, receiver) -> list:
    """Hand every queued CTX report to the GEN handlers, in worker order."""
    delivered = []
    while not sender._send_task_queues[0].empty():
        item = sender._send_task_queues[0].get_nowait()
        if isinstance(item, transfer_mod._SessionQuiescence):
            delivered.append(MessageType.SESSION_QUIESCED)
            receiver._session.process_session_quiesced(item.peer_rank)
            continue
        _endpoint, message = item
        delivered.append(message[0])
        if message[0] == MessageType.KV_AGENT_RESULT:
            Receiver._process_kv_agent_result(receiver, b"", message)
        else:
            Receiver._process_aux_agent_result(receiver, b"", message)
    return delivered


def _kv_result_code(message: list[bytes]) -> AgentResult:
    code = transfer_mod._KV_RESULT_FRAME.unpack(message[1])[4]
    return transfer_mod._AGENT_RESULT_BY_CODE[code]


@pytest.mark.cpu_only
@pytest.mark.parametrize("is_last_slice", [False, True])
def test_routed_bounce_cancel_during_a_write_reports_after_that_write(monkeypatch, is_last_slice):
    rid = 136
    sender, ctx = _make_bounce_ctx(rid)
    ctx.send(_sole_piece(is_last=is_last_slice))
    receiver, session = _make_one_writer_bounce_rx(rid, aux=False)
    dealer = _capture_bounce_results(sender, monkeypatch)

    def admit_then_cancel(task, peer_rank, *_args, **_kwargs):
        with ctx.lock:
            transfer_mod._admit_kv_write_locked(ctx, task, peer_rank)
        assert session.cancel()
        sender._handle_cancel_session([MessageType.CANCEL_SESSION, str(rid).encode(), b"gen", b"0"])
        # The cancellation leaves the admitted peer to the worker that writes it.
        assert not any(isinstance(item, tuple) for item in list(sender._send_task_queues[0].queue))
        return True, None

    sender._submit_transfer = admit_then_cancel
    sender._deliver_kv_to_agent(
        _bounce_kv_write_meta(ctx, rid, 0, is_last=is_last_slice, expected_transfers=1)
    )

    sent = [call.args[0] for call in dealer.send.call_args_list]
    expected = [AgentResult.SUCCESS] + ([] if is_last_slice else [AgentResult.NOT_SUBMITTED])
    assert [_kv_result_code(message) for message in sent] == expected
    assert not ctx._kv_writing_peer_ranks
    for message in sent:
        Receiver._process_kv_agent_result(receiver, b"", message)
    _deliver_ctx_evidence(sender, receiver)
    assert _closes_reusably(session, rid)


@pytest.mark.cpu_only
def test_context_first_bounce_request_after_retirement_reports_no_submission():
    rid = 133
    sender = _make_bounce_ctx_sender()
    ctx = transfer_mod.TxSession(
        rid, DisaggregatedParams(disagg_request_id=rid), sender, prompt_embeds_digest=None
    )
    assert ctx.cancel_local()
    sender.clear_session(rid)
    receiver, session = _make_one_writer_bounce_rx(rid, aux=False)

    info = _bounce_publication(rid)
    dealer = Mock()
    sender._get_or_connect_dealer = Mock(return_value=dealer)
    sender._respond_with_kv(
        b"", [MessageType.REQUEST_DATA, info.to_bytes(), _KV_RESULT_REPORT_TOKEN]
    )
    (message,) = [call.args[0] for call in dealer.send.call_args_list]
    assert _kv_result_code(message) is AgentResult.NOT_SUBMITTED
    Receiver._process_kv_agent_result(receiver, b"", message)
    assert session.has_failed()
    assert _closes_reusably(session, rid)


@pytest.mark.cpu_only
def test_healthy_adp_candidate_fence_expires_on_the_unselected_rank(monkeypatch):
    sender = _make_bounce_ctx_sender()
    now = time.monotonic()
    monkeypatch.setattr(transfer_mod.time, "monotonic", lambda: now)
    rids = range(200, 210)
    for rid in rids:
        info = _bounce_publication(rid)
        info.context_first = False
        sender._add_req_info(rid, 0, info)

    now += sender._STALE_REQ_INFO_TTL_S + 1
    sender.sweep_stale_req_infos()
    assert set(sender._pre_cancelled_rids) == set(rids)
    evidence = [sender._send_task_queues[0].get_nowait() for _ in rids]
    assert {_kv_result_code(message) for _, message in evidence} == {AgentResult.NOT_SUBMITTED}
    # The fence still refuses a late session while the evidence is fresh.
    late = transfer_mod.TxSession(
        200, DisaggregatedParams(disagg_request_id=200), sender, prompt_embeds_digest=None
    )
    assert late.has_failed()
    sender.clear_session(200)

    now += sender._RETIRED_SESSION_TTL_S + 1
    sender.sweep_stale_req_infos()
    now += sender._RETIRED_SESSION_TTL_S + 1
    sender.sweep_stale_req_infos()
    assert not sender._peer_requests
    assert not sender._routed_cancels
    assert not sender._expired_bounce_requests
    assert not sender._expired_publication_fences
    assert not sender._pre_cancelled_rids
    assert not sender._retired_rids


@pytest.mark.cpu_only
def test_explicit_routed_cancel_keeps_a_candidate_fence(monkeypatch):
    rid = 211
    sender = _make_bounce_ctx_sender()
    sender._get_or_connect_thread_dealer = Mock(return_value=Mock())
    now = time.monotonic()
    monkeypatch.setattr(transfer_mod.time, "monotonic", lambda: now)
    sender._add_req_info(rid, 0, _bounce_publication(rid))
    now += sender._STALE_REQ_INFO_TTL_S + 1
    sender.sweep_stale_req_infos()
    sender._handle_cancel_session([MessageType.CANCEL_SESSION, str(rid).encode(), b"gen", b"0"])

    now += sender._RETIRED_SESSION_TTL_S + 1
    sender.sweep_stale_req_infos()
    assert rid in sender._pre_cancelled_rids
    assert not sender._expired_publication_fences


@pytest.mark.cpu_only
@pytest.mark.parametrize("aux_started", [False, True])
def test_routed_bounce_cancel_reports_queued_aux_after_kv_success(aux_started):
    rid = 134
    sender, ctx = _make_bounce_ctx(rid, aux=True)
    ctx.send_aux()
    if aux_started:
        with ctx.lock:
            ctx._direct_aux_started_peer_ranks.add(0)
    receiver, session = _make_one_writer_bounce_rx(rid, aux=True)
    session.process_kv_agent_result(0, 0, True, AgentResult.SUCCESS, _KV_RESULT_REPORT_TOKEN)
    assert session.cancel()

    sender._handle_cancel_session([MessageType.CANCEL_SESSION, str(rid).encode(), b"gen", b"0"])
    delivered = _deliver_ctx_evidence(sender, receiver)

    if aux_started:
        # The started AUX write keeps the slot until its own result arrives, and
        # its peer's KV settlement waits for that write as well.
        assert delivered == [MessageType.SESSION_QUIESCED]
        assert not _closes_reusably(session, rid)
        session.process_aux_agent_result(0, AgentResult.SUCCESS)
    else:
        assert delivered == [
            MessageType.AUX_AGENT_RESULT,
            MessageType.KV_AGENT_RESULT,
            MessageType.SESSION_QUIESCED,
        ]
    assert _closes_reusably(session, rid)


@pytest.mark.cpu_only
def test_aux_worker_reports_failure_when_routed_cancel_wins_admission(monkeypatch):
    rid = 135
    sender, ctx = _make_bounce_ctx(rid, aux=True)
    aux_task = ctx.send_aux()
    dealer = _capture_bounce_results(sender, monkeypatch)

    def cancel_then_refuse(*_args, **_kwargs):
        # The started claim is already taken; cancellation must leave this peer to the worker.
        sender._handle_cancel_session([MessageType.CANCEL_SESSION, str(rid).encode(), b"gen", b"0"])
        raise transfer_mod._TransferNotSubmittedError("NIXL transfer session is closed or fenced")

    sender._submit_transfer = cancel_then_refuse
    sender._deliver_aux_to_agent(_bounce_aux_write_meta(aux_task, rid))

    dealer.send.assert_called_once_with(
        transfer_mod._make_aux_result_msg(
            0, rid, AgentResult.FAILED, kv_result_report_token=_KV_RESULT_REPORT_TOKEN
        )
    )
    queued = [
        item[1] for item in list(sender._send_task_queues[0].queue) if isinstance(item, tuple)
    ]
    # Only the worker reports this AUX peer, then it settles the peer's idle KV.
    assert [message[0] for message in queued] == [MessageType.KV_AGENT_RESULT]
    assert _kv_result_code(queued[0]) is AgentResult.NOT_SUBMITTED
    assert ctx._kv_settled_peer_ranks == {0}


@pytest.mark.cpu_only
def test_failed_legacy_bounce_receive_keeps_waiting_after_session_ack() -> None:
    receiver = _ReceiverProbe()
    receiver._enforce_physical_ownership = False
    receiver._agent = SimpleNamespace(bounce_enabled=True)
    session = _make_rx_session(receiver, 112)
    session.receive(_sole_piece())
    _publish_report_tokens(session, ranks=(0, 1))
    session.process_kv_agent_result(0, 0, True, AgentResult.FAILED, _KV_RESULT_REPORT_TOKEN)
    session.notify_cancel()
    session.process_session_quiesced(1)

    assert session.failed_receive_awaits_writers()
    assert KvCacheTransceiverV2._retirement_blocked(session)
    listener = object.__new__(Receiver)
    listener._shutdown = True
    listener._agent = receiver._agent
    listener._get_session = lambda _: session
    listener._registrar = SimpleNamespace(
        self_rank_info=SimpleNamespace(instance_name="gen", instance_rank=0)
    )
    with ZMQMessenger("DEALER", "inproc://resident-bounce-writer") as dealer:
        listener._get_or_connect_dealer = lambda _: dealer
        dealer.send = Mock(side_effect=AssertionError("blocking send on a shared DEALER"))
        for _ in range(dealer._socket.getsockopt(transfer_mod.zmq.SNDHWM) - 1):
            assert dealer.try_send([b"queued"])
        assert listener.send_cancel_to_senders(112, {"sender"}) == {"sender"}
        assert not listener.send_cancel_to_senders(112, {"sender"})
        with pytest.raises(transfer_mod._RequestNotSent, match="queue full"):
            listener._request_sender_data("sender", b"next", _KV_RESULT_REPORT_TOKEN)


@pytest.mark.cpu_only
@pytest.mark.parametrize("scatter_drained", [False, True])
def test_bounce_sender_reports_physical_failure_only_after_drain(monkeypatch, scatter_drained):
    sender = _make_owned_sender()
    sender._enforce_physical_ownership = False
    sender._device_id = 0
    sender._retirement_timeout_s = 1
    status = Mock()
    status.wait.return_value = False
    status.wait_for_bounce_scatter_drain.return_value = scatter_drained
    status.last_status_str.return_value = "bounce write failed"
    healthy_status = Mock()
    healthy_status.wait.return_value = True
    sender._agent = Mock(bounce_enabled=True)
    sender._agent.check_remote_descs.return_value = True
    sender._agent.submit_transfer_requests.side_effect = [status, healthy_status]
    dealer = Mock()
    sender._get_result_dealer = Mock(return_value=dealer)
    request = Mock(op=transfer_mod.TransferOp.WRITE, remote_name="gen2")
    monkeypatch.setattr(transfer_mod.Sender, "_make_agent_request", Mock(return_value=request))

    def write_to(rid, peer_rank):
        params = DisaggregatedParams(disagg_request_id=rid)
        task = transfer_mod.KVSendTask(_sole_piece(), params, slice_id=0)
        task._enforce_physical_ownership = False
        sender._sessions[rid] = SimpleNamespace(
            kv_tasks=[task],
            lock=threading.Lock(),
            status=SessionStatus.READY,
            set_exception=Mock(),
            _closed=False,
            _routed_cancelled=False,
            has_failed=lambda: False,
        )
        return transfer_mod.WriteMeta(
            task=task,
            expected_transfers=1,
            peer_name=f"gen{peer_rank}",
            peer_rank=peer_rank,
            peer_endpoint=f"receiver{peer_rank}",
            unique_rid=rid,
            src_ptrs=np.array([0x1000], dtype=np.int64),
            dst_ptrs=np.array([0x2000], dtype=np.int64),
            sizes=np.array([0x100], dtype=np.int64),
            slice_id=0,
            requires_destination_drain=True,
            kv_result_report_token=_KV_RESULT_REPORT_TOKEN,
        )

    receiver, gen_session = _make_one_writer_bounce_rx(73, aux=False)
    sender._deliver_kv_to_agent(write_to(73, 2))

    # The worker only probes the drain ACK; it never waits on it.
    status.wait_for_bounce_scatter_drain.assert_called_once_with(0)
    dealer.send.assert_called_once()
    failure = dealer.send.call_args.args[0]
    expected = AgentResult.FAILED_QUIESCED if scatter_drained else AgentResult.FAILED
    assert _kv_result_code(failure) is expected
    Receiver._process_kv_agent_result(receiver, b"", failure)
    assert KvCacheTransceiverV2._retirement_blocked(gen_session) is not scatter_drained
    if not scatter_drained:
        thread = hash((73, 2)) % sender._num_threads
        assert sender._pending_settlements[thread]
        # A healthy write queued behind the failed one runs while its drain is unproven.
        sender._deliver_kv_to_agent(write_to(74, 5))
        assert dealer.send.call_count == 2
        assert _kv_result_code(dealer.send.call_args.args[0]) is AgentResult.SUCCESS
        sender._poll_in_doubt_transfers(thread)
        assert dealer.send.call_count == 2
        assert KvCacheTransceiverV2._retirement_blocked(gen_session)
        status.wait_for_bounce_scatter_drain.return_value = True
        sender._poll_in_doubt_transfers(thread)
        settlement = dealer.send.call_args.args[0]
        assert _kv_result_code(settlement) is AgentResult.FAILED_QUIESCED
        assert not sender._pending_settlements[thread]
        Receiver._process_kv_agent_result(receiver, b"", settlement)
        assert not KvCacheTransceiverV2._retirement_blocked(gen_session)
    assert all(probe.args == (0,) for probe in status.wait_for_bounce_scatter_drain.call_args_list)


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("ranks", "evidence"),
    [
        ((), None),
        ((0, 2, 7), (0, 133)),
        ((64, 65, 66, 67, 68, 69, 70, 71), (64, 255)),
        ((0, 10**6), (frozenset({0, 10**6}),)),
    ],
)
def test_retired_sender_retains_compact_peer_publication_evidence(ranks, evidence):
    rid = 117
    sender = _make_owned_sender()
    session = transfer_mod.TxSession(
        rid, DisaggregatedParams(disagg_request_id=rid), sender, prompt_embeds_digest=None
    )
    sender._peer_requests[rid] = dict.fromkeys(ranks)
    assert session.close()
    retired = sender._retired_rids[rid]
    if evidence is None:
        assert isinstance(retired, float)
    else:
        assert retired[1:] == evidence
    for rank in (0, 1, 2, 7, 63, 64, 68, 71, 72, 10**6):
        assert sender._has_peer_publication_locked(rid, rank) is (rank in ranks)


@pytest.mark.cpu_only
@pytest.mark.parametrize("other_writer_failed", [False, True])
@pytest.mark.parametrize("sender_retired", [False, True])
def test_mixed_bounce_rank_receives_proof_for_fenced_first_publication(
    other_writer_failed, sender_retired
):
    rid = 114
    sender = _make_legacy_sender()
    ctx = transfer_mod.TxSession(
        rid, DisaggregatedParams(disagg_request_id=rid), sender, prompt_embeds_digest=None
    )
    sender._peer_requests[rid] = {0: SimpleNamespace(instance_rank=0)}
    sender._handle_cancel_session([MessageType.CANCEL_SESSION, b"114", b"gen", b"0"])
    if sender_retired:
        assert ctx.close()

    receiver = _make_bounce_receiver_probe()
    session = _make_rx_session(receiver, rid)
    session.receive(_sole_piece())
    _publish_report_tokens(session, ranks=(0, 1))
    session._aux_expected_writers = 1
    result = AgentResult.FAILED if other_writer_failed else AgentResult.SUCCESS
    session.process_kv_agent_result(1, 0, True, result, _KV_RESULT_REPORT_TOKEN)
    session.process_aux_agent_result(1, result)
    assert session.cancel()

    info = transfer_mod.RecvReqInfo(
        sender_req_id=rid,
        instance_name="gen",
        instance_rank=1,
        block_ids_per_layer_groups=[],
        unique_rid=rid,
        aux_slot=0,
        slice_id=0,
        wants_no_submission_result=True,
    )
    sender._respond_with_kv(
        b"", [MessageType.REQUEST_DATA, info.to_bytes(), _KV_RESULT_REPORT_TOKEN]
    )
    assert isinstance(sender._send_task_queues[0].get_nowait(), transfer_mod._SessionQuiescence)
    endpoint, message = sender._send_task_queues[0].get_nowait()
    assert endpoint == "1"
    receiver._get_session = lambda _: session
    Receiver._process_kv_agent_result(receiver, b"", message)

    slot = _OneSlotAllocator(rid)
    slot.apply_reuse_decision(not KvCacheTransceiverV2._retirement_blocked(session))
    assert slot.is_reusable is not other_writer_failed
    if other_writer_failed:
        assert not session.close()
        session._writer_wait_expired = True
        assert KvCacheTransceiverV2._retirement_blocked(session)
        assert not session.close()
        settlement = transfer_mod._make_kv_result_msg(
            1,
            rid,
            0,
            True,
            AgentResult.FAILED_QUIESCED,
            kv_result_report_token=_KV_RESULT_REPORT_TOKEN,
        )
        Receiver._process_kv_agent_result(receiver, b"", settlement)
        assert not KvCacheTransceiverV2._retirement_blocked(session)
        slot.apply_reuse_decision(session.close())
        assert slot.is_reusable
    assert not session.kv_write_verified()
    assert 1 not in (sender._get_req_info(rid) or {})


@pytest.mark.cpu_only
def test_shutdown_waits_for_routed_legacy_write_without_agent_recovery(monkeypatch) -> None:
    sender = _make_owned_sender()
    sender._enforce_physical_ownership = False
    params = DisaggregatedParams(disagg_request_id=113)
    session = transfer_mod.TxSession(113, params, sender, prompt_embeds_digest=None)
    task = transfer_mod.SendTaskBase(params)
    session.kv_tasks.append(task)
    task._native_inflight = 1
    session.cancel_local(by_peer=True, report_unsubmitted_aux=False, routed=True)
    transceiver = object.__new__(KvCacheTransceiverV2)
    transceiver._agent_recovery = False
    transceiver._transfer_worker = SimpleNamespace(_sender=sender)
    transceiver.kv_transfer_timeout_ms = 1000

    def complete_write(_delay):
        assert sender._get_session(113) is session
        task._native_inflight = 0

    sleep = Mock(side_effect=complete_write)
    monkeypatch.setattr(transceiver_mod.time, "sleep", sleep)
    transceiver._close_session_or_raise(session, 113, "shutdown")

    sleep.assert_called_once()
    assert sender._get_session(113) is None


@pytest.mark.cpu_only
def test_sender_failed_result_routes_messages_directly_in_order(monkeypatch) -> None:
    rid = 98
    sender = object.__new__(transfer_mod.Sender)
    sender._enforce_physical_ownership = False
    sender._instance_rank = 5
    sender._registrar = SimpleNamespace(
        get_peer_rank_info=Mock(return_value=SimpleNamespace(self_endpoint="receiver"))
    )
    dealer = Mock()
    sender._get_or_connect_dealer = Mock(return_value=dealer)
    info = transfer_mod.RecvReqInfo(
        sender_req_id=18,
        instance_name="gen",
        instance_rank=2,
        block_ids_per_layer_groups=[],
        unique_rid=rid,
        kv_result_report_token=_KV_RESULT_REPORT_TOKEN,
    )
    kv_message = [MessageType.KV_AGENT_RESULT, b"kv"]
    aux_message = [MessageType.AUX_AGENT_RESULT, b"aux"]
    make_kv_result = Mock(return_value=kv_message)
    make_aux_result = Mock(return_value=aux_message)
    monkeypatch.setattr(transfer_mod, "_make_kv_result_msg", make_kv_result)
    monkeypatch.setattr(transfer_mod, "_make_aux_result_msg", make_aux_result)

    sender._send_failed_result_to_receiver(info, include_aux=True)

    sender._registrar.get_peer_rank_info.assert_called_once_with("gen", 2)
    make_kv_result.assert_called_once_with(
        5, rid, 0, True, AgentResult.FAILED, kv_result_report_token=_KV_RESULT_REPORT_TOKEN
    )
    make_aux_result.assert_called_once_with(
        5, rid, AgentResult.FAILED, kv_result_report_token=_KV_RESULT_REPORT_TOKEN
    )
    sender._get_or_connect_dealer.assert_called_once_with("receiver")
    assert [send.args[0] for send in dealer.send.call_args_list] == [kv_message, aux_message]


@pytest.mark.cpu_only
def test_pre_cancelled_sender_does_not_publish_from_transceiver() -> None:
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    rid = 106
    sender = _make_owned_sender()
    sender._peer_requests_lock = threading.Lock()
    sender._peer_requests = {}
    sender._peer_requests_timestamps = {}
    sender._pre_cancelled_rids = {rid: True}
    params = DisaggregatedParams(
        disagg_request_id=rid,
        schedule_style=DisaggScheduleStyle.GENERATION_FIRST,
    )
    request = SimpleNamespace(
        py_request_id=rid,
        py_disaggregated_params=params,
        py_kv_send_session_retired=False,
        py_kv_transfer_timed_out=False,
        state=LlmRequestState.CONTEXT_INIT,
        set_kv_cache_transfer_start=lambda _timestamp: None,
    )
    transceiver = object.__new__(KvCacheTransceiverV2)
    transceiver._fp4_mla_bridge_enabled = True
    transceiver._enable_pipelined_transfer = False
    transceiver._ever_had_send_session = False
    transceiver._ctx_need_tp_sync = False
    transceiver._ctx_need_pp_sync = False
    transceiver._sender_future_timeout_ms = None
    transceiver.kv_transfer_timeout_ms = None
    transceiver._dist = SimpleNamespace(tp_allgather=lambda values: [values])
    transceiver._send_sessions = {}
    transceiver._send_reqs = {}
    transceiver._validate_bridge_req = Mock(return_value=True)
    sweep_stale_req_infos = Mock()
    transceiver._transfer_worker = SimpleNamespace(
        create_tx_session=lambda _request: transfer_mod.TxSession(
            rid, params, sender, prompt_embeds_digest=None
        ),
        sweep_stale_req_infos=sweep_stale_req_infos,
    )
    transceiver._create_cache_extent = Mock()
    transceiver._finalize_send = Mock()

    transceiver.respond_and_send_async(request)

    session = transceiver._send_sessions[rid]
    assert isinstance(session, transfer_mod.TxSession)
    assert session.status == SessionStatus.CANCELLED
    outcome = session._logical_outcomes.terminal
    assert outcome.status is SessionStatus.CANCELLED
    assert outcome.by_peer is True
    session.close = Mock(wraps=session.close, return_value=False)
    assert session.kv_tasks == []
    assert session.aux_task is None
    assert transceiver._send_reqs == {rid: request}
    assert request.state == LlmRequestState.DISAGG_CONTEXT_TRANS_IN_PROGRESS
    transceiver._create_cache_extent.assert_not_called()
    transceiver._finalize_send.assert_not_called()

    transfers = {rid: request}
    end_transfer = Mock(side_effect=lambda req: transfers.pop(req.py_request_id) is req)
    executor = object.__new__(PyExecutor)
    executor.kv_cache_transceiver = transceiver
    executor.async_transfer_manager = SimpleNamespace(
        requests_in_transfer=lambda: transfers,
        end_transfer=end_transfer,
    )
    executor.active_requests = [request]
    # The reap's trailing rank-local error check is not under test here.
    executor.disagg._check_transfer_errors = Mock()

    with pytest.raises(RuntimeError, match="session close refused"):
        executor.disagg.reap_context_sends(0)

    assert transfers == {rid: request}
    end_transfer.assert_not_called()
    assert transceiver._send_sessions == {rid: session}
    assert transceiver._send_reqs == {rid: request}
    assert request.state == LlmRequestState.DISAGG_CONTEXT_TRANS_IN_PROGRESS
    assert not request.py_kv_send_session_retired
    assert session._logical_outcomes.terminal is outcome

    session.close.return_value = DEFAULT
    executor.disagg.reap_context_sends(0)
    executor.disagg.reap_context_sends(0)

    assert transfers == {}
    end_transfer.assert_called_once_with(request)
    assert session.close.call_count == 2
    assert session._logical_outcomes.terminal is outcome
    assert session.status is SessionStatus.CANCELLED
    assert request.state == LlmRequestState.DISAGG_TRANS_ERROR
    assert request.py_kv_send_session_retired
    assert transceiver._send_sessions == {}
    assert transceiver._send_reqs == {}
    assert sweep_stale_req_infos.call_count == 2


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("bridge_enabled", "has_inflight", "releases_claim"),
    [
        (True, False, True),
        (True, True, False),
        (False, False, False),
    ],
)
def test_bridge_rejection_releases_only_without_physical_owner(
    bridge_enabled: bool,
    has_inflight: bool,
    releases_claim: bool,
) -> None:
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    rid = 107
    request = SimpleNamespace(
        is_context_only_request=True,
        is_context_finished=True,
        is_finished_due_to_length=False,
        is_finished_due_to_cancellation=False,
        is_child=False,
        parent_request_id=None,
        py_request_id=rid,
        py_kv_transfer_start_time=None,
        state=LlmRequestState.CONTEXT_INIT,
    )
    transceiver = SimpleNamespace(
        _fp4_mla_bridge_enabled=bridge_enabled,
        has_retired_send_session=lambda _req: False,
        respond_and_send_async=lambda req: setattr(
            req, "state", LlmRequestState.DISAGG_TRANS_ERROR
        ),
        has_inflight_transfer=lambda _req: has_inflight,
        kv_transfer_timeout_ms=1000,
    )
    async_transfer_manager = SimpleNamespace(
        start_transfer=Mock(),
        end_transfer=Mock(return_value=True),
    )
    executor = object.__new__(PyExecutor)
    executor.kv_cache_transceiver = transceiver
    executor.kv_cache_manager = Mock(spec=[])
    executor.async_transfer_manager = async_transfer_manager
    executor.active_requests = [request]
    executor.canceled_req_ids = []

    executor.disagg.send_completed_context([request])

    async_transfer_manager.start_transfer.assert_called_once_with(request)
    if releases_claim:
        async_transfer_manager.end_transfer.assert_called_once_with(request)
        assert request.py_kv_transfer_start_time is None
    else:
        async_transfer_manager.end_transfer.assert_not_called()
        assert request.py_kv_transfer_start_time is not None


@pytest.mark.cpu_only
@pytest.mark.parametrize("owned", [True, False])
def test_terminal_sender_settles_known_unsubmitted_aux_peer_once(owned: bool) -> None:
    rid = 104
    active_info = transfer_mod.RecvReqInfo(
        sender_req_id=18,
        instance_name="gen",
        instance_rank=1,
        block_ids_per_layer_groups=[],
        unique_rid=rid,
    )
    unsubmitted_info = transfer_mod.RecvReqInfo(
        sender_req_id=18,
        instance_name="gen",
        instance_rank=2,
        block_ids_per_layer_groups=[],
        unique_rid=rid,
    )
    sender = _make_owned_sender()
    sender._peer_requests_lock = threading.Lock()
    sender._peer_requests = {
        rid: {
            active_info.instance_rank: active_info,
            unsubmitted_info.instance_rank: unsubmitted_info,
        }
    }
    sender._send_aux_result_to_receiver = Mock()
    params = DisaggregatedParams(
        disagg_request_id=rid,
        schedule_style=DisaggScheduleStyle.GENERATION_FIRST,
    )
    session = object.__new__(transfer_mod.TxSession)
    session._base_args = SimpleNamespace(params=params)
    session.request_id = rid
    session._sender = sender
    session._enforce_physical_ownership = owned
    if not owned:
        sender._recover_agent = Mock()
    session._direct_aux_started_peer_ranks = set() if owned else {active_info.instance_rank}
    session._need_aux = True
    session._reported_aux_peer_ranks = set()
    session._logical_outcomes = transfer_mod._LogicalOutcomes()
    session.kv_tasks = []
    session.lock = threading.Lock()
    session._exception = None
    session._terminal_status = None
    session._closed = False
    session.aux_task = transfer_mod.AuxSendTask(params, slot=0)
    session.aux_task.bind_logical_outcomes(session._logical_outcomes)
    if owned:
        assert session.aux_task.begin_physical_operation(active_info.instance_rank)

    session.set_exception("request failed before auxiliary submission")
    session.set_exception("duplicate terminal notification")
    sender._send_aux_result_to_receiver.assert_called_once_with(
        unsubmitted_info,
        AgentResult.FAILED,
    )

    assert session._reported_aux_peer_ranks == {unsubmitted_info.instance_rank}
    if owned:
        assert session.aux_task.has_started_physical_operation(active_info.instance_rank)
        assert not session.aux_task.has_started_physical_operation(unsubmitted_info.instance_rank)
        assert not session.aux_task.resources_drained
        session.aux_task.retire_unsubmitted_physical_operation(active_info.instance_rank)
        assert session.aux_task.resources_drained


@pytest.mark.cpu_only
@pytest.mark.parametrize("session_still_registered", [True, False])
@pytest.mark.parametrize(
    ("need_aux", "aux_unclaimed", "context_first", "include_aux"),
    [
        (True, True, False, True),
        # An in-flight auxiliary write reports for this peer itself.
        (True, False, False, False),
        # A context_first sender owes a generation_first receiver this failure,
        # and a context_first receiver none.
        (False, False, False, True),
        (False, False, True, False),
    ],
)
def test_late_request_data_to_terminal_sender_settles_aux(
    session_still_registered: bool,
    need_aux: bool,
    aux_unclaimed: bool,
    context_first: bool,
    include_aux: bool,
) -> None:
    rid = 105
    info = transfer_mod.RecvReqInfo(
        sender_req_id=18,
        instance_name="gen",
        instance_rank=2,
        block_ids_per_layer_groups=[],
        unique_rid=rid,
        context_first=context_first,
    )
    sender = _make_owned_sender()
    sender._save_peer_req_info = Mock()
    sender._send_failed_result_to_receiver = Mock()
    session = SimpleNamespace(
        lock=threading.Lock(),
        _closed=False,
        kv_tasks=[],
        has_failed=Mock(return_value=True),
        _claim_unsubmitted_aux_failures_locked=Mock(return_value=[info] if aux_unclaimed else []),
        _need_aux=need_aux,
        _reported_aux_peer_ranks=set(),
    )
    for name in ("_claim_mismatched_aux_locked", "_claim_aux_terminal_result_locked"):
        setattr(session, name, MethodType(getattr(transfer_mod.TxSession, name), session))
    sender._get_session = Mock(side_effect=[session, session if session_still_registered else None])

    sender._respond_with_kv(
        b"receiver",
        [MessageType.REQUEST_DATA, info.to_bytes(), _KV_RESULT_REPORT_TOKEN],
    )

    if session_still_registered:
        sender._save_peer_req_info.assert_called_once_with(info)
    else:
        sender._save_peer_req_info.assert_not_called()
    session._claim_unsubmitted_aux_failures_locked.assert_called_once_with((info,))
    sender._send_failed_result_to_receiver.assert_called_once_with(info, include_aux=include_aux)
    claimed = not need_aux and not context_first
    assert session._reported_aux_peer_ranks == ({info.instance_rank} if claimed else set())
    # A publication whose report an in-flight write owns stays unclaimed.
    assert session._claim_mismatched_aux_locked(info, None) is None


def _make_sender_with_cleared_session(rid: int) -> transfer_mod.Sender:
    sender = object.__new__(transfer_mod.Sender)
    sender._peer_kv_bindings = transfer_mod.PeerBindingRefresh()
    sender._enforce_physical_ownership = False
    sender._sessions_lock, sender._sessions = threading.Lock(), {rid: object()}
    sender._retired_rids = {}
    sender._pre_cancelled_rids = {}
    sender._peer_requests_lock = threading.Lock()
    sender._peer_requests, sender._peer_requests_timestamps = {}, {}
    sender._save_peer_req_info = Mock()
    sender._send_failed_result_to_receiver = Mock()
    sender.clear_session(rid)
    return sender


@pytest.mark.cpu_only
@pytest.mark.parametrize("retried", [False, True])
def test_request_data_for_a_cleared_session_is_failed_not_parked(retried: bool) -> None:
    """A REQUEST_DATA for an already cleared session is answered FAILED.

    The context side can clear its session (e.g. its transfer timed out while
    the request waited in the generation queue) before the peer asks. Parking
    that REQUEST_DATA as an early generation-first request leaves the peer's
    receive TRANSFERRING forever, pinning its KV pages and batch slot
    (nvbugs/6621362). A retried generation request carries a fresh unique_rid
    but still names the context session by sender_req_id.
    """
    rid = 109
    sender = _make_sender_with_cleared_session(rid)
    info = transfer_mod.RecvReqInfo(
        sender_req_id=rid,
        instance_name="gen",
        instance_rank=0,
        block_ids_per_layer_groups=[],
        unique_rid=rid + 1000 if retried else rid,
        slice_id=0,
    )

    sender._respond_with_kv(
        b"receiver", [MessageType.REQUEST_DATA, info.to_bytes(), _KV_RESULT_REPORT_TOKEN]
    )

    sender._save_peer_req_info.assert_not_called()
    sender._send_failed_result_to_receiver.assert_called_once_with(info, include_aux=False)


@pytest.mark.cpu_only
def test_request_data_for_a_session_not_yet_created_is_still_parked() -> None:
    """An early generation-first REQUEST_DATA is still parked.

    Generation-first peers ask before the context session exists; that
    REQUEST_DATA must keep being saved for setup_session to pick up.
    """
    sender = _make_sender_with_cleared_session(109)
    info = transfer_mod.RecvReqInfo(
        sender_req_id=110,
        instance_name="gen",
        instance_rank=0,
        block_ids_per_layer_groups=[],
        unique_rid=110,
    )

    sender._respond_with_kv(
        b"receiver", [MessageType.REQUEST_DATA, info.to_bytes(), _KV_RESULT_REPORT_TOKEN]
    )

    sender._save_peer_req_info.assert_called_once_with(info)
    sender._send_failed_result_to_receiver.assert_not_called()


@pytest.mark.cpu_only
def test_retried_request_data_for_a_live_session_is_failed_not_parked() -> None:
    """A retry asks under a fresh unique_rid while the session it names is live.

    Looking it up by the fresh id misses the session; parking it as an early
    generation-first request would leave the retry's receive waiting forever.
    """
    ctx_rid = 114
    sender = _make_sender_with_cleared_session(ctx_rid + 1)  # some unrelated retired session
    live_session = object()
    sender._sessions[ctx_rid] = live_session
    info = transfer_mod.RecvReqInfo(
        sender_req_id=ctx_rid,
        instance_name="gen",
        instance_rank=0,
        block_ids_per_layer_groups=[],
        unique_rid=ctx_rid + 1000,
        slice_id=0,
    )

    sender._respond_with_kv(
        b"receiver", [MessageType.REQUEST_DATA, info.to_bytes(), _KV_RESULT_REPORT_TOKEN]
    )

    sender._save_peer_req_info.assert_not_called()
    sender._send_failed_result_to_receiver.assert_called_once_with(info, include_aux=False)
    assert sender._sessions[ctx_rid] is live_session


@pytest.mark.cpu_only
@pytest.mark.parametrize("attempt", ["cleared", "retry-cleared", "retry-live", "terminal"])
@pytest.mark.parametrize("generation_first", [False, True])
def test_cleared_session_failure_reaches_the_waiting_receive(
    attempt: str, generation_first: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A refused attempt settles each published destination under its own id."""
    monkeypatch.setattr(transfer_mod.tensorrt_llm.bindings, "global_steady_clock_now", lambda: 0)
    ctx_rid = 112
    gen_rid = ctx_rid if attempt in ("cleared", "terminal") else ctx_rid + 1000

    receiver = object.__new__(Receiver)
    receiver._enforce_physical_ownership = False
    receiver._sessions_lock = threading.Lock()
    receiver._sessions = {}
    receiver._pre_cancelled_rids = {}
    receiver._shutdown = False
    receiver._sleep_tracker = SleepWriterTracker()
    receiver._registrar = SimpleNamespace(
        self_rank_info=SimpleNamespace(instance_name="gen", instance_rank=0)
    )
    aux = None
    if generation_first:
        aux = transfer_mod.AuxBuffer(max_slot_num=1, beam_width=1, max_draft_len=1)
        session = RxSession(
            request_id=gen_rid,
            params=DisaggregatedParams(
                disagg_request_id=gen_rid, schedule_style=DisaggScheduleStyle.GENERATION_FIRST
            ),
            receiver=receiver,
            aux_buffer=aux,
            prompt_embeds_digest=None,
        )
    else:
        session = _make_rx_session(receiver, gen_rid)

    def publish(task: KVRecvTask) -> None:
        task.expected_transfers = 1
        task._kv_result_report_tokens = {3: _KV_RESULT_REPORT_TOKEN}
        session.mark_transferring(task.slice_id)

    receiver.dispatch_task = publish
    session.receive(_sole_piece())
    assert session.has_transferring_tasks()

    sender = _make_sender_with_cleared_session(ctx_rid)
    if attempt == "retry-live":
        sender._retired_rids.clear()
        sender._sessions[ctx_rid] = object()
    if attempt == "terminal":
        sender._retired_rids.clear()
        sender.setup_session = Mock()
        sender.shutdown = Mock()
        params = DisaggregatedParams(
            disagg_request_id=ctx_rid,
            schedule_style=(
                DisaggScheduleStyle.GENERATION_FIRST
                if generation_first
                else DisaggScheduleStyle.CONTEXT_FIRST
            ),
        )
        tx = transfer_mod.TxSession(ctx_rid, params, sender, prompt_embeds_digest=None)
        tx._terminal_status = SessionStatus.CANCELLED
        sender._sessions[ctx_rid] = tx
    del sender._send_failed_result_to_receiver  # use the real reply path
    sender._instance_rank = 3
    sender._registrar = SimpleNamespace(
        get_peer_rank_info=Mock(return_value=SimpleNamespace(self_endpoint="gen"))
    )
    dealer = Mock()
    sender._get_or_connect_dealer = Mock(return_value=dealer)
    info = transfer_mod.RecvReqInfo(
        sender_req_id=ctx_rid,
        instance_name="gen",
        instance_rank=0,
        block_ids_per_layer_groups=[],
        unique_rid=gen_rid,
        slice_id=0,
        aux_slot=session.aux_slot,
        context_first=not generation_first,
    )

    sender._respond_with_kv(
        b"gen", [MessageType.REQUEST_DATA, info.to_bytes(), _KV_RESULT_REPORT_TOKEN]
    )
    replies = [call.args[0] for call in dealer.send.call_args_list]
    assert len(replies) == (2 if generation_first else 1)
    assert _kv_result_code(replies[0]) is AgentResult.FAILED
    if generation_first:
        receiver._handle_cancel_session(
            [MessageType.CANCEL_SESSION, str(gen_rid).encode("ascii"), b"FAILED"]
        )
    receiver._process_kv_agent_result(b"ctx", replies[0])
    if generation_first:
        assert session.failed_receive_awaits_writers()
        receiver._process_aux_agent_result(b"ctx", replies[1])

    assert session.status == (SessionStatus.CANCELLED if generation_first else SessionStatus.ERROR)
    assert not session.has_transferring_tasks()

    request = SimpleNamespace(request_id=gen_rid)
    transceiver = object.__new__(KvCacheTransceiverV2)
    transceiver._init_receive_cancellation_state()
    transceiver._ever_had_recv_session = True
    transceiver._gen_need_sync = False
    transceiver._mapping = SimpleNamespace(pp_size=1, enable_attention_dp=False, world_size=1)
    transceiver._dist = SimpleNamespace(rank=0)
    transceiver._gen_allgather = Mock()
    transceiver._recv_sessions = {gen_rid: session}
    transceiver._recv_reqs = {gen_rid: request}

    assert transceiver.check_gen_transfer_status(None) == ([], [gen_rid], [])
    assert request.state == LlmRequestState.DISAGG_TRANS_ERROR
    assert gen_rid not in receiver._sessions
    assert receiver._sleep_tracker.pending[(gen_rid, 3)].tokens == {
        (transfer_mod.WriteMetaType.KV, _KV_RESULT_REPORT_TOKEN)
    }
    receiver._process_session_quiesced([MessageType.SESSION_QUIESCED, b"3", str(gen_rid).encode()])
    assert not receiver._sleep_tracker
    assert transceiver.check_gen_transfer_status(None) == ([], [], [])
    if aux is not None:
        assert aux.alloc_slot().id == 0


@pytest.mark.cpu_only
def test_recovery_cancel_before_writer_result_retains_gen_pages(monkeypatch) -> None:
    monkeypatch.setattr(transfer_mod.tensorrt_llm.bindings, "global_steady_clock_now", lambda: 0)
    rid = 119
    receiver, rx, gen, request = _two_writer_receive_failed_by_one(rid, first_result=False)
    sender = _make_sender_with_cleared_session(rid)
    sender.shutdown = Mock()
    sender.setup_session = Mock()
    sender._recover_agent = Mock()
    sender._registrar = SimpleNamespace(
        get_peer_rank_info=lambda *_: SimpleNamespace(self_endpoint="gen")
    )
    sender._peer_requests[rid] = {0: SimpleNamespace(instance_name="gen", instance_rank=0)}
    sender._get_or_connect_dealer = Mock(
        return_value=Mock(send=Mock(side_effect=receiver._handle_cancel_session))
    )
    tx = transfer_mod.TxSession(
        rid, DisaggregatedParams(disagg_request_id=rid), sender, prompt_embeds_digest=None
    )
    task = transfer_mod.SendTaskBase(DisaggregatedParams(disagg_request_id=rid))
    task._native_inflight = 1  # The native WRITE has not retired or reported its result.
    tx.kv_tasks = [task]
    ctx = object.__new__(KvCacheTransceiverV2)
    assert not tx.resources_drained()
    ctx._cancel_failed_transfers({rid: tx}, {rid})
    assert task._native_inflight == 1 and rx.failed_receive_awaits_writers()
    for _ in range(2):
        assert gen.check_gen_transfer_status(0) == ([], [], [])
        assert gen._recv_sessions[rid] is rx and receiver._get_session(rid) is rx
    task._native_inflight = 0
    for rank in (3, 4):
        receiver._process_kv_agent_result(
            b"ctx",
            transfer_mod._make_kv_result_msg(
                rank,
                rid,
                0,
                True,
                AgentResult.FAILED,
                kv_result_report_token=_KV_RESULT_REPORT_TOKEN,
            ),
        )
        if rank == 3:
            assert gen.check_gen_transfer_status(0) == ([], [], [])
            assert gen._recv_sessions[rid] is rx
    assert gen.check_gen_transfer_status(0) == ([], [rid], [])
    assert request.state == LlmRequestState.DISAGG_TRANS_ERROR
    assert rid not in receiver._sessions and rid not in gen._recv_sessions


@pytest.mark.cpu_only
def test_legacy_send_cancellation_waits_for_active_write() -> None:
    rid = 129
    params = DisaggregatedParams(disagg_request_id=rid)
    sender = _make_sender_with_cleared_session(rid)
    sender.setup_session = Mock()
    sender.shutdown = Mock()
    session = transfer_mod.TxSession(rid, params, sender, prompt_embeds_digest=None)
    task = transfer_mod.SendTaskBase(params)
    task.status = transfer_mod.TaskStatus.TRANSFERRING
    session.kv_tasks = [task]
    request = SimpleNamespace(request_id=rid, py_disaggregated_params=params)
    ctx = object.__new__(KvCacheTransceiverV2)
    ctx._wait_reqs = {}
    ctx._send_sessions = {rid: session}
    ctx._send_reqs = {rid: request}
    ctx._recv_sessions = {}

    assert not ctx.cancel_request(request)
    assert ctx._send_sessions == {rid: session}
    assert session.wait_complete(blocking=False) == WaitResult.FAILED
    assert not ctx._ownership_blocks_retirement(session)

    task.status = transfer_mod.TaskStatus.TRANSFERRED
    assert ctx.cancel_request(request)
    assert ctx._send_sessions == {}


def _two_writer_receive_failed_by_one(
    rid: int, timeout_s: float | None = None, *, first_result: bool = True, aux_buffer=None
):
    """A two-writer receive, optionally after context rank 3 answered FAILED.

    Rank 3's session was cleared, so it answers through the real reply path;
    rank 4 has not reported yet. Returns the receiver, the receive, a
    transceiver polling it and the request it carries.
    """
    receiver = _make_owned_receiver()
    receiver._enforce_physical_ownership = False
    receiver._registrar = SimpleNamespace(
        self_rank_info=SimpleNamespace(instance_name="gen", instance_rank=0)
    )
    session = RxSession(
        request_id=rid,
        params=(
            DisaggregatedParams(disagg_request_id=rid)
            if aux_buffer is None
            else DisaggregatedParams(
                disagg_request_id=rid, schedule_style=DisaggScheduleStyle.GENERATION_FIRST
            )
        ),
        receiver=receiver,
        aux_buffer=aux_buffer,
        timeout_s=timeout_s,
        prompt_embeds_digest=None,
    )

    def publish(task: KVRecvTask) -> None:
        task.expected_transfers = 2
        task._kv_result_report_tokens = {3: _KV_RESULT_REPORT_TOKEN, 4: _KV_RESULT_REPORT_TOKEN}
        session.mark_transferring(task.slice_id)

    receiver.dispatch_task = publish
    session.receive(_sole_piece())

    sender = _make_sender_with_cleared_session(rid)
    del sender._send_failed_result_to_receiver  # use the real reply path
    sender._instance_rank = 3
    sender._registrar = SimpleNamespace(
        get_peer_rank_info=Mock(return_value=SimpleNamespace(self_endpoint="gen"))
    )
    dealer = Mock()
    sender._get_or_connect_dealer = Mock(return_value=dealer)
    info = transfer_mod.RecvReqInfo(
        sender_req_id=rid,
        instance_name="gen",
        instance_rank=0,
        block_ids_per_layer_groups=[],
        unique_rid=rid,
        slice_id=0,
    )
    sender._respond_with_kv(
        b"gen", [MessageType.REQUEST_DATA, info.to_bytes(), _KV_RESULT_REPORT_TOKEN]
    )
    (reply,) = [call.args[0] for call in dealer.send.call_args_list]
    if first_result:
        receiver._process_kv_agent_result(b"ctx", reply)

    request = SimpleNamespace(
        request_id=rid,
        py_request_id=rid,
        py_disaggregated_params=DisaggregatedParams(disagg_request_id=rid),
    )
    transceiver = object.__new__(KvCacheTransceiverV2)
    transceiver._init_receive_cancellation_state()
    transceiver._ever_had_recv_session = True
    transceiver._gen_need_sync = False
    transceiver._mapping = SimpleNamespace(pp_size=1, enable_attention_dp=False, world_size=1)
    transceiver._dist = SimpleNamespace(rank=0)
    transceiver._gen_allgather = Mock()
    transceiver._wait_reqs = {}
    transceiver._send_sessions = {}
    transceiver._recv_sessions = {rid: session}
    transceiver._recv_reqs = {rid: request}
    assert session.status == (SessionStatus.ERROR if first_result else SessionStatus.TRANSFERRING)
    return receiver, session, transceiver, request


@pytest.mark.cpu_only
def test_recovery_gen_cancellation_preserves_tp_retirement_vote(monkeypatch) -> None:
    monkeypatch.delenv("TRTLLM_DISABLE_KV_CACHE_TRANSFER_OVERLAP", raising=False)
    rid = 130
    ranks = [_two_writer_receive_failed_by_one(rid, first_result=rank == 1) for rank in range(2)]
    payloads = [None, None]
    barrier = threading.Barrier(2, timeout=5)

    def allgather(rank, value):
        payloads[rank] = value
        barrier.wait()
        gathered = payloads.copy()
        barrier.wait()
        return gathered

    def poll(expected):
        results = queue.Queue()

        def check(gen):
            assert gen.check_gen_transfer_status(0) == expected

        threads = [
            _start_checked_thread(lambda gen=gen: check(gen), results) for _, _, gen, _ in ranks
        ]
        for thread in threads:
            thread.join(timeout=15)
            assert not thread.is_alive()
        _raise_thread_errors(results, expected=2)

    def finish_writer(session, rank):
        session.process_kv_agent_result(
            peer_rank=rank,
            receiver_slice_id=0,
            is_last_slice=True,
            status=AgentResult.SUCCESS,
            kv_result_report_token=_KV_RESULT_REPORT_TOKEN,
        )

    for rank, (receiver, _, gen, _) in enumerate(ranks):
        receiver.send_cancel_to_senders = Mock(return_value=set())
        gen._agent_recovery = gen._gen_need_sync = True
        gen._gen_allgather = lambda value, rank=rank: allgather(rank, value)

    _, cancelled_shard, gen, request = ranks[0]
    finish_writer(cancelled_shard, 3)
    finish_writer(cancelled_shard, 4)
    assert not gen.cancel_request(request)
    assert not cancelled_shard.has_transferring_tasks()
    poll(([], [], []))
    assert all(rid in gen._recv_sessions for _, _, gen, _ in ranks)

    finish_writer(ranks[1][1], 4)
    poll(([], [rid], []))
    assert all(not gen.has_inflight_transfer(req) for _, _, gen, req in ranks)
    assert all(req.state == LlmRequestState.DISAGG_TRANS_ERROR for _, _, _, req in ranks)
    poll(([], [], []))


@pytest.mark.cpu_only
def test_recovery_failure_retains_aux_slot_after_kv_settles(monkeypatch) -> None:
    monkeypatch.setattr(transfer_mod.tensorrt_llm.bindings, "global_steady_clock_now", lambda: 0)
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    aux = transfer_mod.AuxBuffer(max_slot_num=1, beam_width=1, max_draft_len=1)
    rid = 120
    receiver, session, gen, request = _two_writer_receive_failed_by_one(
        rid, first_result=False, aux_buffer=aux
    )
    gen._agent_recovery = True
    request.state = LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS
    request.is_child = request.is_context_only_request = False
    request.is_generation_only_request = True
    request.finish_by_reason = Mock()
    executor = object.__new__(PyExecutor)
    executor.kv_cache_transceiver = gen
    executor.active_requests = [request]
    executor.waiting_queue = Mock()
    executor.canceled_req_ids = [rid]
    executor._try_cancel_request = gen.cancel_request
    executor._handle_errors = Mock()
    for peer in (3, 4):
        receiver._process_kv_agent_result(
            b"ctx",
            transfer_mod._make_kv_result_msg(
                peer,
                rid,
                0,
                True,
                AgentResult.SUCCESS,
                kv_result_report_token=_KV_RESULT_REPORT_TOKEN,
            ),
        )
    receiver._process_aux_agent_result(
        b"ctx",
        transfer_mod._make_aux_result_msg(
            3, rid, AgentResult.SUCCESS, kv_result_report_token=_KV_RESULT_REPORT_TOKEN
        ),
    )
    receiver._handle_cancel_session([MessageType.CANCEL_SESSION, b"120", b"FAILED"])
    executor._handle_canceled_requests()
    executor.disagg.reap_gen_receives(0)
    assert executor.canceled_req_ids == [rid]
    assert not session.close()
    with pytest.raises(ValueError, match="No free auxiliary buffer slots"):
        aux.alloc_slot()

    receiver._process_aux_agent_result(
        b"ctx",
        transfer_mod._make_aux_result_msg(
            4, rid, AgentResult.FAILED, kv_result_report_token=_KV_RESULT_REPORT_TOKEN
        ),
    )
    executor._handle_canceled_requests()
    executor.disagg.reap_gen_receives(0)
    assert request.state == LlmRequestState.DISAGG_TRANS_ERROR
    executor._handle_canceled_requests()
    assert executor.canceled_req_ids == []
    executor.disagg.reap_gen_receives(0)
    request.finish_by_reason.assert_not_called()
    executor._handle_errors.assert_called_once_with(
        error_msg="Error in kv cache transfer for generation requests",
        requests=[request],
        charge_budget=False,
    )
    assert aux.alloc_slot().id == 0


@pytest.mark.cpu_only
@pytest.mark.parametrize("failure_marker_first", [False, True])
def test_sync_recovery_failure_retires_after_delayed_aux_result(
    monkeypatch, failure_marker_first
) -> None:
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor

    monkeypatch.setenv("TRTLLM_DISABLE_KV_CACHE_TRANSFER_OVERLAP", "1")
    monkeypatch.setattr(transfer_mod.tensorrt_llm.bindings, "global_steady_clock_now", lambda: 0)
    aux = transfer_mod.AuxBuffer(max_slot_num=1, beam_width=1, max_draft_len=1)
    rid = 121
    receiver, session, gen, request = _two_writer_receive_failed_by_one(
        rid, first_result=False, aux_buffer=aux
    )
    gen._recv_sessions.clear()
    gen._recv_reqs.clear()
    gen._pending_rank_info_admissions = None
    gen._page_table = None
    gen._create_cache_extent = Mock(return_value=SimpleNamespace(local=_sole_piece()))
    request.is_child = request.is_context_only_request = False
    request.is_generation_only_request = True
    request.py_client_id = 0
    executor = object.__new__(PyExecutor)
    executor.kv_cache_transceiver = gen
    executor.active_requests = [request]
    executor.canceled_req_ids = []
    # The peer completed, but this rank must retain its destination until AUX drains.
    executor.dist = SimpleNamespace(
        tp_size=2,
        cp_size=1,
        pp_size=1,
        world_size=2,
        tp_allgather=Mock(return_value=[([rid], []), ([], [])]),
    )
    executor.enable_attention_dp = False
    executor._fatal_error = None
    executor._pending_transfer_responses = []
    executor._pending_response_terminations = []
    executor._prepare_disagg_gen_resources = Mock()
    executor._wait_for_model_engine_input_copy = Mock()
    executor._enqueue_responses = Mock()
    executor._terminate_request = Mock()

    def fetch(*args, **kwargs):
        for peer in (3, 4):
            receiver._process_kv_agent_result(
                b"ctx",
                transfer_mod._make_kv_result_msg(
                    peer,
                    rid,
                    0,
                    True,
                    AgentResult.FAILED
                    if peer == 3 and not failure_marker_first
                    else AgentResult.SUCCESS,
                    kv_result_report_token=_KV_RESULT_REPORT_TOKEN,
                ),
            )
        receiver._process_aux_agent_result(
            b"ctx",
            transfer_mod._make_aux_result_msg(
                3, rid, AgentResult.SUCCESS, kv_result_report_token=_KV_RESULT_REPORT_TOKEN
            ),
        )
        if failure_marker_first:
            receiver._handle_cancel_session(
                [MessageType.CANCEL_SESSION, str(rid).encode("ascii"), b"FAILED"]
            )

    gen._open_peer_source = Mock(return_value=SimpleNamespace(session=session, fetch=fetch))
    executor.disagg.receive_gen_init([request])
    executor.dist.tp_allgather.assert_called_once_with(([rid], []), small_payload=True)
    assert request.state == LlmRequestState.DISAGG_TRANS_ERROR
    executor.disagg.poll_gen_transfers()
    assert gen.has_inflight_transfer(request)
    assert all(not call.args[0] for call in executor._enqueue_responses.call_args_list)
    executor._terminate_request.assert_not_called()
    with pytest.raises(ValueError, match="No free auxiliary buffer slots"):
        aux.alloc_slot()

    receiver._process_aux_agent_result(
        b"ctx",
        transfer_mod._make_aux_result_msg(
            4, rid, AgentResult.FAILED, kv_result_report_token=_KV_RESULT_REPORT_TOKEN
        ),
    )
    executor.disagg.poll_gen_transfers()
    executor.disagg.poll_gen_transfers()
    ((response_id, response),) = [
        response for call in executor._enqueue_responses.call_args_list for response in call.args[0]
    ]
    assert response_id == rid
    assert response.error_msg == "Error in kv cache transfer for generation requests"
    executor._terminate_request.assert_called_once_with(request)
    gen._gen_allgather.assert_not_called()
    assert rid not in receiver._sessions
    assert rid not in gen._recv_sessions and rid not in gen._recv_reqs
    assert not gen.has_inflight_transfer(request)
    assert aux.alloc_slot().id == 0


@pytest.mark.cpu_only
def test_cancelled_receive_drains_after_no_session_reply_and_sibling_result(monkeypatch) -> None:
    monkeypatch.setattr(transfer_mod.tensorrt_llm.bindings, "global_steady_clock_now", lambda: 0)
    rid = 131
    aux = transfer_mod.AuxBuffer(max_slot_num=1, beam_width=1, max_draft_len=1)
    receiver, session, gen, request = _two_writer_receive_failed_by_one(
        rid, first_result=False, aux_buffer=aux
    )
    sender = _make_sender_with_cleared_session(rid)
    sender._retired_rids.clear()
    sender._instance_rank = 3
    sender._registrar = SimpleNamespace(
        get_peer_rank_info=Mock(return_value=SimpleNamespace(self_endpoint="gen"))
    )
    del sender._send_failed_result_to_receiver
    dealer = Mock()
    sender._get_or_connect_dealer = Mock(return_value=dealer)
    info = transfer_mod.RecvReqInfo(
        sender_req_id=rid,
        instance_name="gen",
        instance_rank=0,
        block_ids_per_layer_groups=[],
        unique_rid=rid,
        aux_slot=0,
        slice_id=0,
        kv_result_report_token=_KV_RESULT_REPORT_TOKEN,
    )
    sender._add_req_info(rid, 0, info)
    receiver.send_cancel_to_senders = Mock(
        side_effect=lambda *_: sender._handle_cancel_session([MessageType.CANCEL_SESSION, b"131"])
    )

    assert not gen.cancel_request(request)
    kv_result, aux_result = [call.args[0] for call in dealer.send.call_args_list]
    receiver._process_kv_agent_result(b"ctx", kv_result)
    receiver._process_aux_agent_result(b"ctx", aux_result)
    assert gen.check_gen_transfer_status(0) == ([], [], [])
    assert session is gen._recv_sessions[rid]
    with pytest.raises(ValueError, match="No free auxiliary buffer slots"):
        aux.alloc_slot()

    session.process_kv_agent_result(
        4, 0, True, AgentResult.SUCCESS, kv_result_report_token=_KV_RESULT_REPORT_TOKEN
    )
    assert gen.check_gen_transfer_status(0) == ([], [], [])
    session.process_aux_agent_result(4, AgentResult.SUCCESS)
    assert gen.check_gen_transfer_status(0) == ([], [], [request])
    assert rid not in gen._recv_sessions and rid not in gen._recv_reqs
    assert rid not in receiver._sessions
    assert aux.alloc_slot().id == 0


@pytest.mark.cpu_only
@pytest.mark.parametrize("sibling", ["succeeds", "fails"])
def test_failed_receive_is_kept_until_every_writer_has_reported(
    sibling: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One writer's FAILED must not free pages that another writer may still be writing.

    Two context ranks write this receive. Rank 3 answers FAILED for its cleared
    session while rank 4 is still writing, so the receive stays open, on every
    poll path, until rank 4 has reported, whatever it reports.
    """
    monkeypatch.setattr(transfer_mod.tensorrt_llm.bindings, "global_steady_clock_now", lambda: 0)
    rid = 115
    receiver, session, transceiver, request = _two_writer_receive_failed_by_one(rid)

    assert session.failed_receive_awaits_writers()
    assert session.wait_complete() is None
    for at_least in (0, None):
        assert transceiver.check_gen_transfer_status(at_least) == ([], [], [])
    assert transceiver._recv_sessions == {rid: session}
    assert rid in receiver._sessions
    assert not hasattr(request, "state")

    result = AgentResult.SUCCESS if sibling == "succeeds" else AgentResult.FAILED
    receiver._process_kv_agent_result(
        b"ctx",
        transfer_mod._make_kv_result_msg(
            4, rid, 0, True, result, kv_result_report_token=_KV_RESULT_REPORT_TOKEN
        ),
    )
    assert not session.failed_receive_awaits_writers()
    assert transceiver.check_gen_transfer_status(None) == ([], [rid], [])
    assert request.state == LlmRequestState.DISAGG_TRANS_ERROR
    assert rid not in receiver._sessions
    assert transceiver._recv_sessions == {}


@pytest.mark.cpu_only
@pytest.mark.parametrize("canceller", ["local", "peer"])
def test_cancel_does_not_free_a_failed_receive_before_its_writers_stop(
    canceller: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cancel after one writer's FAILED keeps the hold until the other writer stops.

    A client abort or a generation-side timeout (``cancel_request``), or a
    peer's CANCEL_SESSION, overrides the failure; it must not free pages rank 4
    is still writing. Before the FAILED reply existed, such a receive stayed
    TRANSFERRING and ``cancel_request`` refused to free it; it still does.
    """
    monkeypatch.setattr(transfer_mod.tensorrt_llm.bindings, "global_steady_clock_now", lambda: 0)
    rid = 118
    receiver, session, transceiver, request = _two_writer_receive_failed_by_one(rid)

    if canceller == "local":
        assert transceiver.cancel_request(request) is False
    else:
        receiver._handle_cancel_session([MessageType.CANCEL_SESSION, str(rid).encode("ascii")])
    assert session.status == SessionStatus.CANCELLED
    assert session.failed_receive_awaits_writers()
    assert session.has_transferring_tasks()
    for at_least in (0, None):
        assert transceiver.check_gen_transfer_status(at_least) == ([], [], [])
    assert transceiver._recv_sessions == {rid: session}
    assert rid in receiver._sessions

    receiver._process_kv_agent_result(
        b"ctx",
        transfer_mod._make_kv_result_msg(
            4, rid, 0, True, AgentResult.SUCCESS, kv_result_report_token=_KV_RESULT_REPORT_TOKEN
        ),
    )
    assert not session.has_transferring_tasks()
    if canceller == "local":
        assert transceiver.cancel_request(request) is True
    else:
        assert transceiver.check_gen_transfer_status(None) == ([], [], [request])
    assert rid not in receiver._sessions
    assert transceiver._recv_sessions == {}


def _drive_sync_receive_of(
    transceiver: KvCacheTransceiverV2,
    session: RxSession,
    request: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> list[bool]:
    """Run ``request_and_receive_sync`` over an already-published ``session``.

    Returns the results of every ``session.close()`` call made from then on.
    """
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
    return closes


@pytest.mark.cpu_only
def test_sync_receive_keeps_a_failed_receive_until_every_writer_has_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The blocking receive's own close uses the reaper's retirement gate.

    Rank 3's FAILED ends the blocking wait while rank 4 has not reported, so
    the receive stays tracked; once rank 4 reports, the reaper retires it
    exactly once.
    """
    monkeypatch.setattr(transfer_mod.tensorrt_llm.bindings, "global_steady_clock_now", lambda: 0)
    rid = 119
    receiver, session, transceiver, request = _two_writer_receive_failed_by_one(rid, 30.0)
    assert session.failed_receive_awaits_writers()

    closes = _drive_sync_receive_of(transceiver, session, request, monkeypatch)

    assert request.state == LlmRequestState.DISAGG_TRANS_ERROR
    assert closes == []
    assert transceiver._recv_sessions == {rid: session}
    assert transceiver._recv_reqs == {rid: request}
    assert rid in receiver._sessions
    assert transceiver.reap_sync_receives() is False
    assert closes == []

    receiver._process_kv_agent_result(
        b"ctx",
        transfer_mod._make_kv_result_msg(
            4, rid, 0, True, AgentResult.SUCCESS, kv_result_report_token=_KV_RESULT_REPORT_TOKEN
        ),
    )
    assert not session.failed_receive_awaits_writers()
    assert transceiver.reap_sync_receives() is True
    assert closes == [True]
    assert transceiver._recv_sessions == {}
    assert transceiver._recv_reqs == {}
    assert rid not in receiver._sessions
    assert transceiver.reap_sync_receives() is False
    assert closes == [True]


@pytest.mark.cpu_only
@pytest.mark.parametrize("cancelled", [False, True])
def test_failed_receive_stops_waiting_for_a_silent_writer(
    cancelled: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A writer that never reports (e.g. its process died) does not pin the receive for good.

    A live writer is ended by its own context-side deadline well within two
    transfer timeouts, so past that the failed receive is retired without it:
    a worker that never acts on its own receive timeout (PP, or idle) would
    otherwise hold its pages and slot forever.
    """
    monkeypatch.setattr(transfer_mod.tensorrt_llm.bindings, "global_steady_clock_now", lambda: 0)
    clock = {"t": 500.0}
    monkeypatch.setattr(transfer_mod.time, "monotonic", lambda: clock["t"])
    rid = 116
    timeout_s = 10.0
    receiver, session, transceiver, request = _two_writer_receive_failed_by_one(rid, timeout_s)

    receiver.send_cancel_to_senders = Mock(return_value=set())

    assert transceiver.check_gen_transfer_status(0) == ([], [], [])  # the wait starts here
    clock["t"] += 2 * timeout_s
    if cancelled:
        assert session.cancel()
    assert session.failed_receive_awaits_writers()
    assert transceiver.check_gen_transfer_status(None) == ([], [], [])
    assert transceiver._recv_sessions == {rid: session}

    clock["t"] += 0.5
    assert not session.failed_receive_awaits_writers()
    if cancelled:
        # A cancelled receive keeps the silent writer's KV pages until it settles.
        assert session.has_transferring_tasks()
        assert transceiver.check_gen_transfer_status(None) == ([], [], [])
        assert transceiver._recv_sessions == {rid: session}
        session.process_kv_agent_result(4, 0, True, AgentResult.FAILED, _KV_RESULT_REPORT_TOKEN)
        assert not session.has_transferring_tasks()
        assert transceiver.check_gen_transfer_status(None) == ([], [], [request])
    else:
        assert not session.has_transferring_tasks()
        assert transceiver.check_gen_transfer_status(None) == ([], [rid], [])
        assert request.state == LlmRequestState.DISAGG_TRANS_ERROR
    assert rid not in receiver._sessions


@pytest.mark.cpu_only
@pytest.mark.parametrize("writer_b", ["delayed", "lost"])
def test_failed_aux_receive_bounds_its_wait_for_a_silent_aux_writer(
    writer_b: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A silent AUX writer bounds the request's wait; its slot is quarantined, never reused."""
    monkeypatch.setattr(transfer_mod.tensorrt_llm.bindings, "global_steady_clock_now", lambda: 0)
    clock = {"t": 500.0}
    monkeypatch.setattr(transfer_mod.time, "monotonic", lambda: clock["t"])
    aux = transfer_mod.AuxBuffer(max_slot_num=1, beam_width=1, max_draft_len=1)
    rid = 142
    timeout_s = 10.0
    receiver, session, gen, request = _two_writer_receive_failed_by_one(
        rid, timeout_s, first_result=False, aux_buffer=aux
    )
    receiver.send_cancel_to_senders = Mock(return_value=set())
    for peer in (3, 4):
        session.process_kv_agent_result(peer, 0, True, AgentResult.SUCCESS, _KV_RESULT_REPORT_TOKEN)
    session.process_aux_agent_result(3, AgentResult.FAILED)

    assert gen.check_gen_transfer_status(0) == ([], [], [])  # the wait starts here
    clock["t"] += 2 * timeout_s
    assert session.cancel()
    assert gen.check_gen_transfer_status(None) == ([], [], [])
    assert not session.close()
    with pytest.raises(ValueError, match="No free auxiliary buffer slots"):
        aux.alloc_slot()

    if writer_b == "delayed":
        session.process_aux_agent_result(4, AgentResult.SUCCESS)
    else:
        clock["t"] += 0.5
    assert not session.failed_receive_awaits_writers()
    assert not session.has_transferring_tasks()
    assert gen.check_gen_transfer_status(None) == ([], [], [request])
    assert rid not in receiver._sessions and gen._recv_sessions == {}
    if writer_b == "delayed":
        assert aux.alloc_slot().id == 0
    else:
        # The lost writer may still write the slot, so it is never handed out again.
        with pytest.raises(ValueError, match="No free auxiliary buffer slots"):
            aux.alloc_slot()


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("context_first", "session_live", "answered"),
    [(True, False, True), (False, False, False), (True, True, False)],
)
def test_stale_context_first_request_data_is_answered_when_swept(
    context_first: bool, session_live: bool, answered: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A context-first REQUEST_DATA no session took within the TTL is answered FAILED.

    Dropping it leaves the peer's receive waiting for good, e.g. when it asks
    after the cleared-session markers expire. Generation-first entries may
    legitimately stay unclaimed (ADP broadcast to non-assigned DP ranks) and are
    only evicted. An entry whose session is live is neither dropped nor answered.
    """
    rid = 117
    clock = {"t": 1000.0}
    monkeypatch.setattr(transfer_mod.time, "monotonic", lambda: clock["t"])
    make_result = Mock(return_value=[MessageType.KV_AGENT_RESULT, b"failed"])
    monkeypatch.setattr(transfer_mod, "_make_kv_result_msg", make_result)
    sender = object.__new__(transfer_mod.Sender)
    sender._sessions_lock = threading.Lock()
    sender._sessions = {rid: object()} if session_live else {}
    sender._retired_rids = {}
    sender._peer_requests_lock = threading.Lock()
    sender._instance_rank = 5
    sender._num_threads = 1
    sender._send_task_queues = [queue.Queue()]
    sender._registrar = SimpleNamespace(
        get_peer_rank_info=Mock(return_value=SimpleNamespace(self_endpoint="gen")),
    )
    info = transfer_mod.RecvReqInfo(
        sender_req_id=rid,
        instance_name="gen",
        instance_rank=0,
        block_ids_per_layer_groups=[],
        unique_rid=rid,
        slice_id=0,
        context_first=context_first,
    )
    info.kv_result_report_token = _KV_RESULT_REPORT_TOKEN
    sender._peer_requests = {rid: {info.instance_rank: info}}
    sender._peer_requests_timestamps = {rid: clock["t"]}

    clock["t"] += transfer_mod.Sender._STALE_REQ_INFO_TTL_S + 1.0
    sender.sweep_stale_req_infos()

    queued = []
    while not sender._send_task_queues[0].empty():
        queued.append(sender._send_task_queues[0].get_nowait())
    if answered:
        make_result.assert_called_once_with(
            5, rid, 0, True, AgentResult.FAILED, kv_result_report_token=_KV_RESULT_REPORT_TOKEN
        )
        assert queued == [("gen", [MessageType.KV_AGENT_RESULT, b"failed"])]
    else:
        make_result.assert_not_called()
        assert queued == []
    assert (rid in sender._peer_requests) is session_live


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("status", "receiver_ready", "waiting"),
    [
        (SessionStatus.INIT, False, True),
        # Ranks that already asked are being written while others are queued.
        (SessionStatus.TRANSFERRING, False, True),
        (SessionStatus.READY, True, False),
        (SessionStatus.TRANSFERRING, True, False),
        (SessionStatus.CANCELLED, False, False),
        (SessionStatus.ERROR, False, False),
        (None, False, False),
    ],
)
def test_context_send_waits_for_peer_until_every_rank_asked(
    status, receiver_ready: bool, waiting: bool
) -> None:
    """A live send waits until every peer rank has asked, whatever its writes do.

    A send that was retired (e.g. by a peer's CANCEL_SESSION) or failed is not
    waiting: it must time out normally rather than be held for the whole
    peer-wait ceiling.
    """
    rid = 111
    transceiver = object.__new__(KvCacheTransceiverV2)
    transceiver._send_sessions = (
        {}
        if status is None
        else {
            rid: SimpleNamespace(status=status, receiver_ready=receiver_ready, peer_ready_time=7.0)
        }
    )
    request = SimpleNamespace(
        py_request_id=rid,
        py_disaggregated_params=DisaggregatedParams(disagg_request_id=rid),
    )

    assert transceiver.context_transfer_is_waiting_for_peer(request) is waiting
    expected_ready_time = None if status is None else 7.0
    assert transceiver.context_transfer_peer_ready_time(request) == expected_ready_time


@pytest.mark.cpu_only
def test_send_session_records_when_every_peer_rank_asked(monkeypatch) -> None:
    rid = 113
    clock = {"t": 50.0}
    monkeypatch.setattr(transfer_mod.time, "monotonic", lambda: clock["t"])
    sender = object.__new__(transfer_mod.Sender)
    sender._peer_requests_lock = threading.Lock()
    sender._peer_requests, sender._peer_requests_timestamps = {}, {}
    sender._registrar = SimpleNamespace(
        get_peer_rank_info=Mock(return_value=SimpleNamespace(dp_rank=0)),
        get_peer_overlap=Mock(return_value=SimpleNamespace(ranks=[0, 1])),
    )
    session = SimpleNamespace(receiver_ready=False, peer_ready_time=None)
    sender._sessions = {rid: session}

    def ask(rank: int) -> None:
        sender._save_peer_req_info(
            transfer_mod.RecvReqInfo(
                sender_req_id=rid,
                instance_name="gen",
                instance_rank=rank,
                block_ids_per_layer_groups=[],
                unique_rid=rid,
            )
        )

    ask(0)
    assert (session.receiver_ready, session.peer_ready_time) == (False, None)

    clock["t"] += 3.0
    ask(1)
    assert (session.receiver_ready, session.peer_ready_time) == (True, 53.0)


class _ReadinessOrderSession(SimpleNamespace):
    """Send session stub that fails if it is marked ready before it has a ready time."""

    def __setattr__(self, name, value) -> None:
        if name == "receiver_ready" and value:
            assert getattr(self, "peer_ready_time", None) is not None, (
                "receiver_ready was published before peer_ready_time"
            )
        super().__setattr__(name, value)


@pytest.mark.cpu_only
@pytest.mark.parametrize("peers_asked_first", [False, True])
def test_send_session_publishes_peer_ready_time_before_receiver_ready(
    peers_asked_first: bool, monkeypatch
) -> None:
    """The executor reads receiver_ready and peer_ready_time without the session lock.

    Seeing the flag without the time would measure the send from when it was
    posted and could expire it right after its peers asked. Both the peer's
    last REQUEST_DATA and a session set up after its peers asked mark it ready.
    """
    rid = 114
    monkeypatch.setattr(transfer_mod.time, "monotonic", lambda: 70.0)
    sender = object.__new__(transfer_mod.Sender)
    sender._sessions_lock = threading.Lock()
    sender._peer_requests_lock = threading.Lock()
    sender._peer_requests, sender._peer_requests_timestamps = {}, {}
    sender._shutdown_requested = False
    sender._retired_rids, sender._pre_cancelled_rids, sender._sessions = {}, {}, {}
    sender._enforce_physical_ownership = True
    sender._registrar = SimpleNamespace(
        get_peer_rank_info=Mock(return_value=SimpleNamespace(dp_rank=0)),
        get_peer_overlap=Mock(return_value=SimpleNamespace(ranks=[0])),
    )
    session = _ReadinessOrderSession(
        disagg_request_id=rid,
        lock=threading.Lock(),
        receiver_ready=False,
        peer_ready_time=None,
        _enforce_physical_ownership=None,
    )
    info = transfer_mod.RecvReqInfo(
        sender_req_id=rid,
        instance_name="gen",
        instance_rank=0,
        block_ids_per_layer_groups=[],
        unique_rid=rid,
    )

    if peers_asked_first:
        sender._save_peer_req_info(info)
        sender.setup_session(session)
    else:
        sender.setup_session(session)
        sender._save_peer_req_info(info)
    assert (session.receiver_ready, session.peer_ready_time) == (True, 70.0)


@pytest.mark.cpu_only
def test_cleared_session_markers_expire_oldest_first(monkeypatch) -> None:
    """Expired markers are dropped from the front; younger ones are kept."""
    clock = {"t": 1000.0}
    monkeypatch.setattr(transfer_mod.time, "monotonic", lambda: clock["t"])
    sender = _make_sender_with_cleared_session(109)
    clock["t"] += 10.0
    sender._sessions[110] = object()
    sender.clear_session(110)
    clock["t"] += 10.0
    sender._sessions[109] = object()  # 109 is set up and cleared again: it moves to the back
    sender.clear_session(109)
    assert list(sender._retired_rids) == [110, 109]

    clock["t"] += transfer_mod.Sender._RETIRED_SESSION_TTL_S - 15.0  # 110 is 5 s short of the TTL
    sender.sweep_stale_req_infos()
    assert list(sender._retired_rids) == [110, 109]

    clock["t"] += 7.0  # 110 is now past the TTL, 109 is not
    sender.sweep_stale_req_infos()
    assert list(sender._retired_rids) == [109]

    clock["t"] += 10.0
    sender.sweep_stale_req_infos()
    assert sender._retired_rids == {}


@pytest.mark.cpu_only
def test_aux_build_failure_reports_safe_pre_submission_failure(monkeypatch) -> None:
    rid = 98
    peer_rank = 2
    sender = _make_owned_sender()
    sender._instance_rank = 5
    sender._device_id = 0
    sender._agent = Mock()
    sender._registrar = SimpleNamespace(
        self_rank_info=SimpleNamespace(instance_name="ctx", instance_rank=5)
    )
    dealer = Mock()
    sender._get_or_connect_thread_dealer = Mock(return_value=dealer)
    task = transfer_mod.AuxSendTask(
        DisaggregatedParams(disagg_request_id=rid),
        slot=0,
    )
    assert task.begin_physical_operation(peer_rank)
    session = SimpleNamespace(
        aux_task=task,
        set_exception=Mock(),
        _claim_aux_terminal_result=Mock(return_value=True),
    )
    sender._sessions = {rid: session}
    write_meta = transfer_mod.WriteMeta(
        task=task,
        expected_transfers=1,
        peer_name="gen2",
        peer_rank=peer_rank,
        peer_endpoint="receiver",
        unique_rid=rid,
        src_ptrs=np.array([0x1000], dtype=np.int64),
        dst_ptrs=np.array([0x2000], dtype=np.int64),
        sizes=np.array([0x100], dtype=np.int64),
        meta_type=transfer_mod.WriteMetaType.AUX,
        kv_result_report_token=_KV_RESULT_REPORT_TOKEN,
    )
    monkeypatch.setattr(
        transfer_mod.Sender,
        "_make_agent_request",
        Mock(side_effect=RuntimeError("descriptor build failed")),
    )

    sender._deliver_aux_to_agent(write_meta)

    sender._agent.submit_transfer_requests.assert_not_called()
    assert task.resources_drained
    assert task.status == transfer_mod.TaskStatus.ERROR
    session._claim_aux_terminal_result.assert_called_once_with(peer_rank)
    dealer.send.assert_called_once_with(
        [
            MessageType.AUX_AGENT_RESULT,
            b"5",
            b"98",
            AgentResult.FAILED.value.encode("ascii"),
            _KV_RESULT_REPORT_TOKEN,
        ]
    )


@pytest.mark.cpu_only
def test_kv_build_failure_reports_safe_pre_submission_failure(monkeypatch) -> None:
    rid = 99
    peer_rank = 2
    receiver_slice_id = 7
    sender = _make_owned_sender()
    sender._device_id = 0
    sender._agent = Mock()
    dealer = Mock()
    sender._get_result_dealer = Mock(return_value=dealer)
    task = transfer_mod.KVSendTask(
        _sole_piece(),
        DisaggregatedParams(disagg_request_id=rid),
        slice_id=0,
    )
    assert task.begin_physical_operation(peer_rank)
    sender._sessions = {
        rid: SimpleNamespace(
            kv_tasks=[task],
            lock=threading.Lock(),
            status=SessionStatus.READY,
        )
    }
    write_meta = transfer_mod.WriteMeta(
        task=task,
        expected_transfers=1,
        peer_name="gen2",
        peer_rank=peer_rank,
        peer_endpoint="receiver",
        unique_rid=rid,
        src_ptrs=np.array([0x1000], dtype=np.int64),
        dst_ptrs=np.array([0x2000], dtype=np.int64),
        sizes=np.array([0x100], dtype=np.int64),
        slice_id=0,
        receiver_slice_id=receiver_slice_id,
        is_last_slice=False,
    )
    monkeypatch.setattr(
        transfer_mod.Sender,
        "_make_agent_request",
        Mock(side_effect=RuntimeError("descriptor build failed")),
    )

    sender._deliver_kv_to_agent(write_meta)

    sender._agent.submit_transfer_requests.assert_not_called()
    assert task.resources_drained
    assert task.status == transfer_mod.TaskStatus.ERROR
    sender._get_result_dealer.assert_called_once_with("receiver", legacy_shared=True, owned=True)
    dealer.send_interruptible.assert_called_once()
    assert dealer.send_interruptible.call_args.kwargs["should_retry"] == sender._can_retry_result
    instance_rank, result_rid, result_slice, is_last, status_code, _ = (
        transfer_mod._KV_RESULT_FRAME.unpack(dealer.send_interruptible.call_args.args[0][1])
    )
    assert (instance_rank, result_rid, result_slice, is_last) == (
        sender._instance_rank,
        rid,
        receiver_slice_id,
        True,
    )
    assert transfer_mod._AGENT_RESULT_BY_CODE[status_code] == AgentResult.FAILED


@pytest.mark.cpu_only
def test_owned_kv_build_failure_settles_every_published_peer(monkeypatch) -> None:
    rid = 100
    sender = _make_owned_sender()
    sender._num_threads = 1
    sender._send_task_queues = [queue.Queue()]
    sender._registrar = SimpleNamespace(
        get_peer_rank_info=Mock(return_value=SimpleNamespace(self_endpoint="receiver"))
    )
    task = transfer_mod.KVSendTask(
        _sole_piece(),
        DisaggregatedParams(disagg_request_id=rid),
        slice_id=0,
    )
    sender._sessions = {
        rid: SimpleNamespace(
            lock=threading.Lock(),
            _closed=False,
            has_failed=lambda: False,
        )
    }
    peers = {
        rank: transfer_mod.RecvReqInfo(
            sender_req_id=18,
            instance_name="gen",
            instance_rank=rank,
            block_ids_per_layer_groups=[],
            unique_rid=rid,
            slice_id=rank,
            # An unset sender style schedules as context_first, so its peers must too.
            context_first=True,
        )
        for rank in (1, 2)
    }
    build = Mock(side_effect=RuntimeError("descriptor build failed"))
    monkeypatch.setattr(sender, "_build_kv_write_meta", build)

    with pytest.raises(RuntimeError, match="descriptor build failed"):
        sender.dispatch_task(task, peers)

    build.assert_called_once_with(task, peers[1])
    assert task.resources_drained
    assert {rank: operation.state for rank, operation in task._physical_operations.items()} == {
        1: transfer_mod._PhysicalOperationState.NOT_SUBMITTED,
        2: transfer_mod._PhysicalOperationState.NOT_SUBMITTED,
    }
    results = [sender._send_task_queues[0].get_nowait() for _ in peers]
    assert sender._send_task_queues[0].empty()
    assert {endpoint for endpoint, _ in results} == {"receiver"}
    assert {transfer_mod._KV_RESULT_FRAME.unpack(message[1])[2] for _, message in results} == {
        1,
        2,
    }


@pytest.mark.cpu_only
def test_legacy_aux_dispatch_remains_fail_fast() -> None:
    sender = object.__new__(transfer_mod.Sender)
    sender._enforce_physical_ownership = False
    sender._dispatch_task_to_peer = Mock(side_effect=RuntimeError("first peer failed"))
    task = transfer_mod.AuxSendTask(
        DisaggregatedParams(disagg_request_id=101),
        slot=0,
    )
    peers = {
        rank: transfer_mod.RecvReqInfo(
            sender_req_id=18,
            instance_name="gen",
            instance_rank=rank,
            block_ids_per_layer_groups=[],
            unique_rid=101,
        )
        for rank in (1, 2)
    }

    with pytest.raises(RuntimeError, match="first peer failed"):
        sender.dispatch_task(task, peers)

    sender._dispatch_task_to_peer.assert_called_once_with(task, peers[1])


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "meta_type", [transfer_mod.WriteMetaType.KV, transfer_mod.WriteMetaType.AUX]
)
@pytest.mark.parametrize("failure_mode", ["false", "submit_exception", "wait_exception"])
def test_ambiguous_sender_result_retains_source_and_reports_in_doubt(
    monkeypatch: pytest.MonkeyPatch,
    meta_type: transfer_mod.WriteMetaType,
    failure_mode: str,
) -> None:
    rid = 102
    peer_rank = 2
    sender = _make_owned_sender()
    sender._device_id = 0
    sender._registrar = SimpleNamespace(self_rank_info=Mock())
    emit_event = Mock()
    monkeypatch.setattr(transfer_mod.disagg_diagnostics, "emit_event", emit_event)
    monkeypatch.setattr(
        transfer_mod.disagg_diagnostics, "DISAGG_TRANSFER_DIAGNOSTICS_ENABLED", True
    )
    wait = Mock(return_value=False)
    detail = "ERROR"
    if failure_mode == "wait_exception":
        wait.side_effect = RuntimeError("wait failed")
        detail = "wait failed"
    status = SimpleNamespace(wait=wait, last_status_str=lambda: "ERROR")

    def submit(_request):
        if failure_mode == "submit_exception":
            raise RuntimeError("submit failed")
        return status

    if failure_mode == "submit_exception":
        detail = "submit failed"
    sender._agent = SimpleNamespace(
        name="nixl",
        submit_transfer_requests=submit,
        check_remote_descs=lambda _name, _descs: True,
    )
    dealer = Mock()
    sender._get_result_dealer = Mock(return_value=dealer)
    request = Mock(op="WRITE", remote_name="gen2")
    monkeypatch.setattr(transfer_mod.Sender, "_make_agent_request", Mock(return_value=request))

    params = DisaggregatedParams(
        disagg_request_id=rid,
        schedule_style=DisaggScheduleStyle.GENERATION_FIRST,
    )
    if meta_type == transfer_mod.WriteMetaType.KV:
        task = transfer_mod.KVSendTask(_sole_piece(), params, slice_id=0)
        task._unique_rid = rid
        session = SimpleNamespace(
            kv_tasks=[task],
            lock=threading.Lock(),
            status=SessionStatus.READY,
        )
    else:
        task = transfer_mod.AuxSendTask(params, slot=0)
        task._unique_rid = rid
        set_exception = Mock(side_effect=lambda reason: task.fail(RuntimeError(reason)))
        session = SimpleNamespace(
            aux_task=task,
            set_exception=set_exception,
            _claim_aux_terminal_result=Mock(return_value=True),
        )
    assert task.begin_physical_operation(peer_rank)
    sender._sessions = {rid: session}
    write_meta = transfer_mod.WriteMeta(
        task=task,
        expected_transfers=1,
        peer_name="gen2",
        peer_rank=peer_rank,
        peer_endpoint="receiver",
        unique_rid=rid,
        src_ptrs=np.array([0x1000], dtype=np.int64),
        dst_ptrs=np.array([0x2000], dtype=np.int64),
        sizes=np.array([0x100], dtype=np.int64),
        slice_id=0,
        receiver_slice_id=0,
        is_last_slice=True,
        meta_type=meta_type,
        transfer_bytes=0x100,
    )

    if meta_type == transfer_mod.WriteMetaType.KV:
        sender._deliver_kv_to_agent(write_meta)
        status_code = transfer_mod._KV_RESULT_FRAME.unpack(dealer.send.call_args.args[0][1])[4]
        assert transfer_mod._AGENT_RESULT_BY_CODE[status_code] == AgentResult.IN_DOUBT
        expected_events = ["ctx_backend_submit_start"]
        if failure_mode != "submit_exception":
            expected_events.append("ctx_backend_submitted")
        assert [call.args[0] for call in emit_event.call_args_list] == expected_events
    else:
        sender._deliver_aux_to_agent(write_meta)
        assert dealer.send.call_args.args[0][3] == AgentResult.IN_DOUBT.value.encode("ascii")
        session.set_exception.assert_called_once_with(
            f"aux transfer agent request failed: {detail}"
        )

    dealer.send.assert_called_once()
    assert task.status == transfer_mod.TaskStatus.ERROR
    assert not task.resources_drained
    expected_status = None if failure_mode == "submit_exception" else status
    operation = task._physical_operations[peer_rank]
    assert operation.state is transfer_mod._PhysicalOperationState.IN_DOUBT
    assert operation.request is request
    assert operation.status is expected_status
    assert sender._ownership_poisoned is not None


@pytest.mark.cpu_only
@pytest.mark.parametrize("status", [AgentResult.SUCCESS.value.encode("ascii"), b"\xff"])
def test_receiver_retains_destination_on_malformed_aux_result(status: bytes) -> None:
    """A malformed authenticated aux result fails the transfer but keeps the slot owned."""
    rid = 104
    receiver = _make_owned_receiver()
    session = RxSession(
        request_id=rid,
        params=DisaggregatedParams(
            disagg_request_id=rid, schedule_style=DisaggScheduleStyle.GENERATION_FIRST
        ),
        receiver=receiver,
        prompt_embeds_digest=None,
    )
    task = session.prepare_receive(_sole_piece())
    task.expected_transfers = 1
    assert session.try_begin_transfer(task.slice_id, set(), writer_cohort={0})
    _publish_report_tokens(session)
    session.process_kv_agent_result(
        0, 0, True, AgentResult.FAILED, kv_result_report_token=_KV_RESULT_REPORT_TOKEN
    )
    message = transfer_mod._make_aux_result_msg(
        0, rid, AgentResult.SUCCESS, kv_result_report_token=_KV_RESULT_REPORT_TOKEN
    )
    message[3] = status
    message += [b"", b""] if status != b"\xff" else []
    Receiver._process_aux_agent_result(
        SimpleNamespace(_get_session=lambda _rid: session), b"", message
    )

    assert session._aux_status == transfer_mod.TaskStatus.ERROR
    assert not session.resources_drained()
    assert session.close() is False
    # This test intentionally models evidence that never settles.
    session._closed = True
    receiver._sessions.clear()


@pytest.mark.cpu_only
@pytest.mark.parametrize("auxiliary", [False, True])
def test_receiver_in_doubt_retains_destination_and_closes_admission(
    auxiliary: bool,
) -> None:
    rid = 103
    receiver = _make_owned_receiver()
    params = DisaggregatedParams(
        disagg_request_id=rid,
        schedule_style=DisaggScheduleStyle.GENERATION_FIRST,
    )
    session = RxSession(request_id=rid, params=params, receiver=receiver, prompt_embeds_digest=None)
    task = session.prepare_receive(_sole_piece())
    assert task is not None
    task.expected_transfers = 1
    assert session.try_begin_transfer(task.slice_id, set(), writer_cohort={0})

    if auxiliary:
        _publish_report_tokens(session)
        session.process_kv_agent_result(
            0, 0, True, AgentResult.FAILED, kv_result_report_token=_KV_RESULT_REPORT_TOKEN
        )
        assert task.resources_drained
        session.process_aux_agent_result(0, AgentResult.IN_DOUBT)
        assert session._aux_status == transfer_mod.TaskStatus.ERROR
    else:
        session.process_aux_agent_result(0, AgentResult.FAILED)
        assert session._aux_physical_owner is not None
        assert session._aux_physical_owner.resources_drained
        _publish_report_tokens(session)
        session.process_kv_agent_result(
            0, 0, True, AgentResult.IN_DOUBT, kv_result_report_token=_KV_RESULT_REPORT_TOKEN
        )
        assert task.status == transfer_mod.TaskStatus.ERROR

    assert session.status == SessionStatus.ERROR
    assert not session.resources_drained()
    assert session.close() is False
    with pytest.raises(RuntimeError, match="admission is quarantined"):
        RxSession(
            request_id=rid + 1,
            params=DisaggregatedParams(disagg_request_id=rid + 1),
            receiver=receiver,
            prompt_embeds_digest=None,
        )

    # This test intentionally models evidence that never settles.
    session._closed = True
    receiver._sessions.clear()


@pytest.mark.cpu_only
def test_receiver_setup_rejection_releases_aux_slot() -> None:
    rid = 105
    receiver = _make_owned_receiver()
    receiver._shutdown = True
    aux_buffer = Mock()
    aux_buffer.alloc_slot.return_value = SimpleNamespace(id=7)

    with pytest.raises(RuntimeError, match="after Receiver shutdown"):
        RxSession(
            request_id=rid,
            params=DisaggregatedParams(
                disagg_request_id=rid,
                schedule_style=DisaggScheduleStyle.GENERATION_FIRST,
            ),
            receiver=receiver,
            aux_buffer=aux_buffer,
            prompt_embeds_digest=None,
        )

    aux_buffer.free_slot.assert_called_once_with(7)
    assert receiver._sessions == {}


@pytest.mark.cpu_only
def test_sender_replies_with_retryable_registration_error_after_shutdown_request(
    monkeypatch,
) -> None:
    sender = _make_owned_sender()
    sender._shutdown_requested = True
    sender._messenger = Mock()
    sender._device_id, sender._registrar, sender._agent = 0, Mock(), Mock()
    set_device, cuda_set_device, cuassert, decode = Mock(), Mock(), Mock(), Mock()
    monkeypatch.setattr(transfer_mod.torch.cuda, "set_device", set_device)
    monkeypatch.setattr(transfer_mod.cudart, "cudaSetDevice", cuda_set_device)
    monkeypatch.setattr(transfer_mod, "CUASSERT", cuassert)
    monkeypatch.setattr(transfer_mod.RankInfo, "from_bytes", decode)

    sender._register_peer_rank(b"route-1", [transfer_mod.MessageType.REGISTER_RANK_INFO, b"rank"])

    sender._messenger.send.assert_called_once_with(
        [b"route-1", transfer_mod.MessageType.REGISTER_RANK_INFO_RETRYABLE_ERROR]
    )
    set_device.assert_not_called()
    cuda_set_device.assert_not_called()
    cuassert.assert_not_called()
    decode.assert_not_called()
    sender._registrar.register.assert_not_called()
    sender._agent.load_remote_agent.assert_not_called()


@pytest.mark.cpu_only
def test_sender_registration_does_not_wait_for_active_transfer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sender = _make_owned_sender()
    sender._device_id, sender._registrar, sender._agent = 0, Mock(), Mock()
    task = transfer_mod.SendTaskBase(DisaggregatedParams(disagg_request_id=1))
    assert task.begin_physical_operation(7)
    sender._sessions[1] = SimpleNamespace(kv_tasks=[task])
    peer = SimpleNamespace(
        instance_name="gen",
        instance_rank=2,
        transfer_engine_info=b"descriptor",
    )
    monkeypatch.setattr(transfer_mod.torch.cuda, "set_device", Mock())
    monkeypatch.setattr(transfer_mod.cudart, "cudaSetDevice", Mock(return_value=0))
    monkeypatch.setattr(transfer_mod, "CUASSERT", Mock())
    monkeypatch.setattr(transfer_mod.RankInfo, "from_bytes", Mock(return_value=peer))
    thread_results: queue.Queue[Exception | None] = queue.Queue()
    registration = _start_checked_thread(
        lambda: sender._register_peer_rank(b"", [b"", b"rank"]),
        thread_results,
    )
    registration.join(timeout=10)
    assert not registration.is_alive()
    _raise_thread_errors(thread_results, expected=1)

    sender._registrar.register.assert_called_once_with("gen", 2, peer)
    sender._agent.load_remote_agent.assert_called_once_with("gen2", b"descriptor")
    assert sender._loaded_remote_agents == {"gen2"}
    assert not task.resources_drained


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("ownership_enabled", "legacy_shared", "uses_shared_dealer"),
    [
        (False, True, True),
        (False, False, False),
        (True, True, False),
        (True, False, False),
    ],
)
def test_sender_result_dealer_preserves_legacy_early_failure_routing(
    ownership_enabled: bool,
    legacy_shared: bool,
    uses_shared_dealer: bool,
) -> None:
    sender = object.__new__(transfer_mod.Sender)
    sender._enforce_physical_ownership = ownership_enabled
    shared_dealer = Mock()
    thread_dealer = Mock()
    sender._get_or_connect_dealer = Mock(return_value=shared_dealer)
    sender._get_or_connect_thread_dealer = Mock(return_value=thread_dealer)

    dealer = sender._get_result_dealer("receiver", legacy_shared=legacy_shared)

    assert dealer is (shared_dealer if uses_shared_dealer else thread_dealer)
    if uses_shared_dealer:
        sender._get_or_connect_dealer.assert_called_once_with("receiver")
        sender._get_or_connect_thread_dealer.assert_not_called()
    else:
        sender._get_or_connect_dealer.assert_not_called()
        sender._get_or_connect_thread_dealer.assert_called_once_with("receiver")


@pytest.mark.cpu_only
def test_sender_physical_operation_records_explicit_safe_terminals() -> None:
    task = transfer_mod.SendTaskBase(DisaggregatedParams(disagg_request_id=92))
    assert task.resources_drained

    unsubmitted_peer = 6
    assert task.begin_physical_operation(unsubmitted_peer)
    assert not task.resources_drained
    assert (
        task._physical_operations[unsubmitted_peer].state
        is transfer_mod._PhysicalOperationState.ADMITTED
    )
    task.retire_unsubmitted_physical_operation(unsubmitted_peer)
    assert (
        task._physical_operations[unsubmitted_peer].state
        is transfer_mod._PhysicalOperationState.NOT_SUBMITTED
    )
    assert task.resources_drained
    task.retire_unsubmitted_physical_operation(unsubmitted_peer)
    assert not task.begin_physical_operation(unsubmitted_peer)

    submitted_peer = 7
    request = Mock()
    status = Mock()
    assert task.begin_physical_operation(submitted_peer)
    # One safely retired peer cannot authorize source reuse while a sibling
    # operation remains active.
    assert not task.resources_drained
    with pytest.raises(RuntimeError, match="expected SUBMITTING"):
        task.record_backend_submission(submitted_peer, status)
    task.begin_backend_submission(submitted_peer, request)
    operation = task._physical_operations[submitted_peer]
    assert operation.state is transfer_mod._PhysicalOperationState.SUBMITTING
    assert operation.request is request
    assert operation.status is None
    task.record_backend_submission(submitted_peer, status)
    assert operation.state is transfer_mod._PhysicalOperationState.SUBMITTED
    assert operation.status is status
    assert not task.resources_drained
    task.retire_backend_done_physical_operation(submitted_peer)
    assert operation.state is transfer_mod._PhysicalOperationState.BACKEND_DONE
    assert operation.request is None
    assert operation.status is None
    assert task.resources_drained
    task.retire_backend_done_physical_operation(submitted_peer)
    assert not task.begin_physical_operation(submitted_peer)


@pytest.mark.cpu_only
def test_sender_physical_operation_admission_is_atomic_and_preserves_evidence() -> None:
    task = transfer_mod.SendTaskBase(DisaggregatedParams(disagg_request_id=93))
    peer_rank = 7
    contender_count = 8
    start = threading.Barrier(contender_count + 1, timeout=10)
    admissions: queue.Queue[bool] = queue.Queue()
    thread_results: queue.Queue[Exception | None] = queue.Queue()

    def admit() -> None:
        start.wait()
        admissions.put(task.begin_physical_operation(peer_rank))

    contenders = [_start_checked_thread(admit, thread_results) for _ in range(contender_count)]
    start.wait()
    for contender in contenders:
        contender.join(timeout=10)
        assert not contender.is_alive()
    _raise_thread_errors(thread_results, expected=contender_count)

    assert sum(admissions.get_nowait() for _ in range(contender_count)) == 1
    operation = task._physical_operations[peer_rank]
    request = Mock()
    status = Mock()
    task.begin_backend_submission(peer_rank, request)
    task.record_backend_submission(peer_rank, status)

    assert not task.begin_physical_operation(peer_rank)
    assert task._physical_operations[peer_rank] is operation
    assert operation.request is request
    assert operation.status is status

    task.mark_physical_operation_in_doubt(peer_rank)
    task.mark_physical_operation_in_doubt(peer_rank)
    assert operation.state is transfer_mod._PhysicalOperationState.IN_DOUBT
    assert operation.request is request
    assert operation.status is status


@pytest.mark.cpu_only
@pytest.mark.parametrize("submitted", [False, True])
def test_sender_physical_operation_rejects_unproven_retirement(submitted: bool) -> None:
    task = transfer_mod.SendTaskBase(DisaggregatedParams(disagg_request_id=93))
    peer_rank = 7
    request = Mock()
    status = Mock()
    assert task.begin_physical_operation(peer_rank)
    task.begin_backend_submission(peer_rank, request)
    if submitted:
        task.record_backend_submission(peer_rank, status)

    with pytest.raises(RuntimeError, match="expected ADMITTED"):
        task.retire_unsubmitted_physical_operation(peer_rank)
    if not submitted:
        with pytest.raises(RuntimeError, match="expected SUBMITTED, BACKEND_DONE"):
            task.retire_backend_done_physical_operation(peer_rank)
    task.mark_physical_operation_in_doubt(peer_rank)
    operation = task._physical_operations[peer_rank]
    assert operation.state is transfer_mod._PhysicalOperationState.IN_DOUBT
    assert operation.request is request
    assert operation.status is (status if submitted else None)
    assert not task.resources_drained
    with pytest.raises(RuntimeError, match="IN_DOUBT"):
        task.retire_unsubmitted_physical_operation(peer_rank)
    with pytest.raises(RuntimeError, match="IN_DOUBT"):
        task.retire_backend_done_physical_operation(peer_rank)


@pytest.mark.cpu_only
@pytest.mark.parametrize("lookup_raises", [False, True])
def test_rejected_descriptor_does_not_poison_later_write(lookup_raises: bool) -> None:
    rejected = transfer_mod.SendTaskBase(DisaggregatedParams(disagg_request_id=12))
    assert rejected.begin_physical_operation(7)
    sender = _make_owned_sender()
    sender._shutdown = True
    status = Mock(wait=Mock(return_value=True))
    sender._agent = Mock(submit_transfer_requests=Mock(return_value=status))
    sender._agent.check_remote_descs.side_effect = [
        RuntimeError("metadata lookup failed") if lookup_raises else False,
        True,
    ]
    request = Mock(op=transfer_mod.TransferOp.WRITE, remote_name="peer")
    with pytest.raises(transfer_mod._TransferNotSubmittedError):
        sender._submit_transfer(rejected, 7, request)
    sender._agent.check_remote_descs.assert_called_once_with("peer", request.dst_descs)
    sender._agent.submit_transfer_requests.assert_not_called()
    operation = rejected._physical_operations[7]
    assert operation.state is transfer_mod._PhysicalOperationState.NOT_SUBMITTED
    assert operation.request is None
    assert operation.status is None
    assert rejected.resources_drained
    assert sender._ownership_poisoned is None

    later = transfer_mod.SendTaskBase(DisaggregatedParams(disagg_request_id=13))
    assert later.begin_physical_operation(8)
    valid = Mock(op=transfer_mod.TransferOp.WRITE, remote_name="peer")
    assert sender._submit_transfer(later, 8, valid) == (True, None)
    sender._agent.submit_transfer_requests.assert_called_once_with(valid)
    assert later._physical_operations[8].state is transfer_mod._PhysicalOperationState.BACKEND_DONE
    assert later.resources_drained
    assert sender._ownership_poisoned is None


@pytest.mark.cpu_only
def test_submission_exception_after_preflight_remains_in_doubt() -> None:
    task = transfer_mod.SendTaskBase(DisaggregatedParams(disagg_request_id=12))
    assert task.begin_physical_operation(7)
    sender = _make_owned_sender()
    sender._shutdown = True
    error = RuntimeError("submission outcome unknown")
    sender._agent = Mock(
        check_remote_descs=Mock(return_value=True),
        submit_transfer_requests=Mock(side_effect=error),
    )
    request = Mock(op=transfer_mod.TransferOp.WRITE, remote_name="peer")
    assert sender._submit_transfer(task, 7, request) == (False, str(error))
    assert sender._ownership_poisoned is error
    assert task._physical_operations[7].state is transfer_mod._PhysicalOperationState.IN_DOUBT
    assert not task.resources_drained


@pytest.mark.cpu_only
def test_sender_retires_only_after_backend_done() -> None:
    sender = _make_owned_sender()
    done = transfer_mod.SendTaskBase(DisaggregatedParams(disagg_request_id=92))
    done_request = Mock()

    def wait() -> bool:
        operation = done._physical_operations[7]
        assert operation.state is transfer_mod._PhysicalOperationState.SUBMITTED
        assert operation.request is done_request
        assert operation.status is done_status
        assert not done.resources_drained
        return True

    done_status = SimpleNamespace(wait=wait)
    sender._agent = SimpleNamespace(submit_transfer_requests=lambda _request: done_status)

    assert done.begin_physical_operation(7)
    assert sender._submit_transfer(done, 7, done_request) == (True, None)
    operation = done._physical_operations[7]
    assert operation.state is transfer_mod._PhysicalOperationState.BACKEND_DONE
    assert operation.request is None
    assert operation.status is None
    assert done.resources_drained


@pytest.mark.cpu_only
def test_poisoned_sender_retires_only_unsubmitted_operation() -> None:
    sender = _make_owned_sender()
    sender._agent = Mock()
    task = transfer_mod.SendTaskBase(DisaggregatedParams(disagg_request_id=95))
    request = Mock()

    assert task.begin_physical_operation(7)
    sender._ownership_poisoned = RuntimeError("prior ambiguous transfer")
    with pytest.raises(
        transfer_mod._TransferNotSubmittedError,
        match="before backend submission",
    ):
        sender._submit_transfer(task, 7, request)

    sender._agent.submit_transfer_requests.assert_not_called()
    assert sender._ownership_poisoned is not None
    assert task.resources_drained


@pytest.mark.cpu_only
def test_rejected_sender_slice_addresses_receiver_task(monkeypatch) -> None:
    rid = 96
    sender = object.__new__(transfer_mod.Sender)
    sender._instance_rank = 5
    sender._registrar = SimpleNamespace(
        get_peer_rank_info=Mock(return_value=SimpleNamespace(self_endpoint="receiver"))
    )
    sender._num_threads = 1
    sender._send_task_queues = [queue.Queue()]
    task = transfer_mod.KVSendTask(
        _sole_piece(is_last=False),
        DisaggregatedParams(disagg_request_id=rid),
        slice_id=3,
    )
    info = transfer_mod.RecvReqInfo(
        sender_req_id=17,
        instance_name="gen",
        instance_rank=2,
        block_ids_per_layer_groups=[],
        unique_rid=rid,
        slice_id=0,
        kv_result_report_token=_KV_RESULT_REPORT_TOKEN,
    )
    make_result = Mock(return_value=[MessageType.KV_AGENT_RESULT, b"failed"])
    monkeypatch.setattr(transfer_mod, "_make_kv_result_msg", make_result)

    sender._send_failed_task_result_to_receiver(task, info)

    make_result.assert_called_once_with(
        5, rid, 0, True, AgentResult.FAILED, kv_result_report_token=_KV_RESULT_REPORT_TOKEN
    )
    assert sender._send_task_queues[0].get_nowait() == (
        "receiver",
        [MessageType.KV_AGENT_RESULT, b"failed"],
    )


@pytest.mark.cpu_only
def test_gen_first_aux_owner_uses_anonymous_no_retry_writer_count() -> None:
    receiver = _ReceiverProbe()
    session = RxSession(
        request_id=94,
        params=DisaggregatedParams(
            disagg_request_id=94,
            schedule_style=DisaggScheduleStyle.GENERATION_FIRST,
        ),
        receiver=receiver,
        prompt_embeds_digest=None,
    )
    task = session.prepare_receive(_sole_piece())
    assert task is not None
    task.expected_transfers = 2
    published_writers: set[int] = set()

    def publish() -> None:
        published_writers.update({0, 1, 2, 3})

    assert session.try_begin_transfer(
        task.slice_id,
        set(),
        writer_cohort=None,
        publish=publish,
        published_writers=published_writers,
    )
    aux_owner = session._aux_physical_owner
    assert aux_owner is not None
    assert aux_owner._writer_cohort is None
    assert not aux_owner.resources_drained

    session.process_aux_agent_result(2, AgentResult.FAILED)
    assert not aux_owner.resources_drained
    session.process_aux_agent_result(3, AgentResult.SUCCESS)
    assert aux_owner.resources_drained


@pytest.mark.cpu_only
def test_fp4_mla_bridge_uses_production_cache_layout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mapping = SimpleNamespace(enable_attention_dp=True, pp_size=1, cp_size=1)
    manager = object.__new__(KVCacheManagerV2)
    manager.is_disagg = True
    manager.dtype = DataType.NVFP4
    manager.kv_cache_type = CacheTypeCpp.SELFKONLY
    config = SimpleNamespace(
        backend="NIXL",
        transceiver_runtime="PYTHON",
        kv_transfer_timeout_ms=60_000,
        kv_cache_bounce_size_mb=0,
        enable_pipelined_transfer=False,
    )
    profile = (mapping, manager, config)

    bridge_env = transceiver_mod._FP4_MLA_OWNERSHIP_BRIDGE_ENV
    monkeypatch.setattr(transceiver_mod, "use_pure_python_transfer_agent", lambda: False)
    monkeypatch.delenv(bridge_env, raising=False)
    monkeypatch.delenv("TRTLLM_DISAGG_NO_RETRY", raising=False)
    monkeypatch.delenv("TRTLLM_DISABLE_KV_CACHE_TRANSFER_OVERLAP", raising=False)
    monkeypatch.delenv("TRTLLM_DISAGG_LAYERWISE", raising=False)
    assert not transceiver_mod._validate_fp4_mla_bridge_profile(*profile)
    monkeypatch.setenv("TRTLLM_DISAGG_NO_RETRY", "1")
    assert not transceiver_mod._validate_fp4_mla_bridge_profile(*profile)
    monkeypatch.setenv(bridge_env, "1")
    assert transceiver_mod._validate_fp4_mla_bridge_profile(*profile)

    for attribute, value in (
        ("is_disagg", False),
        ("dtype", DataType.BF16),
        ("kv_cache_type", CacheTypeCpp.SELF),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(manager, attribute, value)
            with pytest.raises(ValueError, match="FP4 MLA lifecycle bridge requires"):
                transceiver_mod._validate_fp4_mla_bridge_profile(*profile)
    with monkeypatch.context() as patch:
        patch.setattr(mapping, "enable_attention_dp", False)
        with pytest.raises(ValueError, match="no-retry ADP"):
            transceiver_mod._validate_fp4_mla_bridge_profile(*profile)

    with monkeypatch.context() as patch:
        patch.setattr(config, "enable_pipelined_transfer", True)
        with pytest.raises(ValueError, match="monolithic"):
            transceiver_mod._validate_fp4_mla_bridge_profile(*profile)

    with monkeypatch.context() as patch:
        patch.setattr(transceiver_mod, "use_pure_python_transfer_agent", lambda: True)
        with pytest.raises(ValueError, match=r"C\+\+ NIXL agent binding"):
            transceiver_mod._validate_fp4_mla_bridge_profile(*profile)

    for target, attribute, value in (
        (config, "kv_transfer_timeout_ms", None),
        (config, "kv_cache_bounce_size_mb", 1),
        (mapping, "pp_size", 2),
        (mapping, "cp_size", 2),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(target, attribute, value)
            with pytest.raises(ValueError, match="FP4 MLA lifecycle bridge requires"):
                transceiver_mod._validate_fp4_mla_bridge_profile(*profile)

    for variable in (
        "TRTLLM_DISABLE_KV_CACHE_TRANSFER_OVERLAP",
        "TRTLLM_DISAGG_LAYERWISE",
    ):
        with monkeypatch.context() as patch:
            patch.setenv(variable, "1")
            with pytest.raises(ValueError, match="FP4 MLA lifecycle bridge requires"):
                transceiver_mod._validate_fp4_mla_bridge_profile(*profile)


@pytest.mark.cpu_only
def test_fp4_mla_bridge_roots_send_and_receive_requests_before_admission() -> None:
    rid = 101
    params = SimpleNamespace(
        schedule_style=DisaggScheduleStyle.GENERATION_FIRST,
        disagg_request_id=rid,
    )
    kv_slice = _sole_piece()

    send_req = SimpleNamespace(
        py_disaggregated_params=params,
        state=LlmRequestState.CONTEXT_INIT,
        set_kv_cache_transfer_start=lambda _timestamp: None,
    )
    sender = object.__new__(KvCacheTransceiverV2)
    sender._fp4_mla_bridge_enabled = True
    sender._enable_pipelined_transfer = False
    sender._send_reqs = {}

    send_tasks = []

    def send_after_rooting(_chunk: Chunk) -> None:
        assert sender._send_reqs[rid] is send_req
        send_tasks.append(SimpleNamespace(status=None, _exception=None))

    send_session = SimpleNamespace(
        send=send_after_rooting,
        kv_tasks=send_tasks,
        _enforce_physical_ownership=True,
        set_exception=Mock(),
        has_failed=Mock(return_value=False),
    )
    sender._get_or_create_send_session = Mock(return_value=send_session)
    sender._create_cache_extent = Mock(return_value=CacheExtent(name=rid, local=kv_slice))
    sender._finalize_send = Mock()

    sender.respond_and_send_async(send_req)

    assert send_req.state == LlmRequestState.DISAGG_CONTEXT_TRANS_IN_PROGRESS
    sender._finalize_send.assert_called_once_with(send_req, send_session)

    recv_req = SimpleNamespace(
        py_disaggregated_params=params,
        py_request_id=rid,
        state=LlmRequestState.GENERATION_IN_PROGRESS,
        set_kv_cache_transfer_start=lambda _timestamp: None,
    )
    receiver = object.__new__(KvCacheTransceiverV2)
    receiver._fp4_mla_bridge_enabled = True
    receiver._recv_sessions = {}
    receiver._recv_reqs = {}
    receiver._kv_size_rank_factor = 1
    receiver._page_table = None
    receiver._mapping = SimpleNamespace(cp_size=1)

    recv_tasks = []

    def receive_after_rooting(_chunk: Chunk, expected_write_bytes=None) -> None:
        assert receiver._recv_reqs[rid] is recv_req
        recv_tasks.append(SimpleNamespace(status=None, _exception=None))

    recv_session = SimpleNamespace(
        receive=receive_after_rooting, fail_admission=Mock(), _kv_tasks=recv_tasks
    )
    receiver._transfer_worker = SimpleNamespace(create_rx_session=Mock(return_value=recv_session))
    receiver._create_cache_extent = Mock(return_value=CacheExtent(name=rid, local=kv_slice))

    receiver.request_and_receive_async(recv_req)

    assert recv_req.state == LlmRequestState.DISAGG_GENERATION_TRANS_IN_PROGRESS
    assert receiver._recv_sessions == {rid: recv_session}


@pytest.mark.cpu_only
def test_fp4_mla_bridge_rejects_requests_outside_qualified_protocol() -> None:
    transceiver = object.__new__(KvCacheTransceiverV2)
    transceiver._fp4_mla_bridge_enabled = True
    valid = SimpleNamespace(
        schedule_style=DisaggScheduleStyle.GENERATION_FIRST,
        disagg_request_id=1,
    )
    valid_req = SimpleNamespace(
        py_disaggregated_params=valid,
        state=LlmRequestState.GENERATION_IN_PROGRESS,
    )
    assert transceiver._validate_bridge_req(valid_req)
    assert valid_req.state == LlmRequestState.GENERATION_IN_PROGRESS

    invalid_cases = (
        (None, False),
        (
            SimpleNamespace(
                schedule_style=DisaggScheduleStyle.CONTEXT_FIRST,
                disagg_request_id=1,
            ),
            False,
        ),
        (
            SimpleNamespace(
                schedule_style=DisaggScheduleStyle.GENERATION_FIRST,
                disagg_request_id=None,
            ),
            False,
        ),
        (valid, True),
    )
    for params, synchronous in invalid_cases:
        req = SimpleNamespace(
            py_disaggregated_params=params,
            state=LlmRequestState.GENERATION_IN_PROGRESS,
        )
        assert not transceiver._validate_bridge_req(req, synchronous=synchronous)
        assert req.state == LlmRequestState.DISAGG_TRANS_ERROR

    context_first = invalid_cases[1][0]
    req = SimpleNamespace(
        py_disaggregated_params=context_first,
        state=LlmRequestState.GENERATION_IN_PROGRESS,
    )
    transceiver.request_and_receive_async(req)
    assert req.state == LlmRequestState.DISAGG_TRANS_ERROR


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "peer_rank, token",
    [
        # Known writer, wrong token: the compare_digest branch.
        (0, b"wrong-token-xxx!"),
        # A writer that was never handed a token: the missing-token branch.
        (5, _KV_RESULT_REPORT_TOKEN),
    ],
    ids=["wrong_token", "unpublished_writer"],
)
def test_kv_result_with_bad_report_token_is_rejected(peer_rank: int, token: bytes) -> None:
    receiver = _ReceiverProbe()
    session = _make_rx_session(receiver, rid=201)
    session.receive(_sole_piece())
    task = session._kv_tasks[0]
    # Only writer 0 is handed a token.
    task._kv_result_report_tokens = {0: _KV_RESULT_REPORT_TOKEN}

    with pytest.raises(ValueError, match="report token"):
        session.process_kv_agent_result(
            peer_rank=peer_rank,
            receiver_slice_id=0,
            is_last_slice=True,
            status=AgentResult.SUCCESS,
            kv_result_report_token=token,
        )
    assert task.status != transfer_mod.TaskStatus.TRANSFERRED


@pytest.mark.cpu_only
@pytest.mark.parametrize("ctx_cancels_first", [False, True])
def test_bounce_cancel_settles_unsubmitted_destination_in_either_cancel_order(ctx_cancels_first):
    rid = 137
    sender, ctx = _make_bounce_ctx(rid)
    receiver, session = _make_one_writer_bounce_rx(rid, aux=False)
    routed = [MessageType.CANCEL_SESSION, str(rid).encode(), b"gen", b"0"]

    if ctx_cancels_first:
        assert ctx.cancel_local()
        assert session.cancel()
        sender._handle_cancel_session(routed)
    else:
        assert session.cancel()
        sender._handle_cancel_session(routed)
        assert not ctx.cancel_local()
    delivered = _deliver_ctx_evidence(sender, receiver)

    assert delivered.count(MessageType.KV_AGENT_RESULT) == 1
    assert _closes_reusably(session, rid)
    # The settled destination admits no later write from this session.
    request = SimpleNamespace(op=transfer_mod.TransferOp.WRITE, remote_name="gen", dst_descs=())
    sender._agent = SimpleNamespace(check_remote_descs=lambda *_: True, bounce_enabled=True)
    ctx.send(_sole_piece())
    with pytest.raises(transfer_mod._TransferNotSubmittedError):
        sender._submit_fallback_transfer(
            ctx.kv_tasks[0], 0, request, (request,), None, ctx, owned=False
        )


@pytest.mark.cpu_only
@pytest.mark.parametrize("publication", ["active", "sleep", "stale_binding", "aux"])
def test_bounce_cancel_replays_after_full_result_backlog(monkeypatch, publication) -> None:
    rid = 137
    aux = publication == "aux"
    if publication in ("active", "aux"):
        sender, ctx = _make_bounce_ctx(rid, aux=aux)
    else:
        sender, ctx = _make_bounce_ctx_sender(), None
    receiver, session = _make_one_writer_bounce_rx(rid, aux=aux)
    if aux:
        ctx.send_aux()
        ctx._kv_settled_peer_ranks.add(0)
        session.process_kv_agent_result(0, 0, True, AgentResult.SUCCESS, _KV_RESULT_REPORT_TOKEN)
    session._kv_tasks[0]._writer_routes = ["ctx"]
    session._sender_endpoints = {"ctx"}
    sender._MAX_DEFERRED_RESULTS = 1
    sender._thread_local = threading.local()
    sender._context_first_ownership = False
    monkeypatch.setattr(transfer_mod.torch.cuda, "set_device", Mock())
    monkeypatch.setattr(transfer_mod.cudart, "cudaSetDevice", Mock(return_value=0))
    monkeypatch.setattr(transfer_mod, "CUASSERT", Mock())
    tasks = sender._send_task_queues[0]
    tasks.put(("0", sender._no_submission_msg(136, 0, _KV_RESULT_REPORT_TOKEN)))
    full = threading.Event()
    recovered = threading.Event()
    flushed = threading.Event()
    delivered = threading.Event()
    results = []

    def send(frames):
        if not recovered.is_set():
            return False
        if frames[0] == MessageType.AUX_AGENT_RESULT:
            results.append(frames)
            delivered.set()
        elif frames[0] == MessageType.KV_AGENT_RESULT:
            if transfer_mod._KV_RESULT_FRAME.unpack(frames[1])[1] == rid:
                results.append(frames)
                delivered.set()
            else:
                flushed.set()
        return True

    cancel_frames = [MessageType.CANCEL_SESSION, str(rid).encode(), b"gen", b"0"]
    if ctx is None:
        sender._sleep_fenced = publication == "sleep"
        sender._publication_timeout_s = 900.0
        info = _bounce_publication(rid)
        frames = [MessageType.REQUEST_DATA, info.to_bytes(), _KV_RESULT_REPORT_TOKEN]
        if publication == "stale_binding":
            sender._registrar.self_rank_info = SimpleNamespace(instance_name="ctx", instance_rank=0)
            sender._peer_kv_bindings.record("gen0", 1, b"new")
            frames.append(transfer_mod.msgpack.packb(("ctx", 0)))
            cancel_frames.extend([b"ctx", _KV_RESULT_REPORT_TOKEN])
        sender._respond_with_kv(b"peer", frames)
        assert not sender._peer_requests

    def cancel(request_id, targets, **kwargs):
        assert request_id == rid
        sender._handle_cancel_session(cancel_frames)
        return targets

    receiver.send_cancel_to_senders = cancel
    sender._get_or_connect_thread_dealer = Mock(return_value=SimpleNamespace(try_send=send))
    with monkeypatch.context() as patch:
        if ctx is None:
            # The first cancel can arrive after an entire GEN receive budget.
            now = time.monotonic()
            patch.setattr(transfer_mod.time, "monotonic", lambda: now)
            now += 601.0
            sender.sweep_stale_req_infos()
            now += 299.0
            sender.sweep_stale_req_infos()
        assert session.cancel()
    tasks.put(full)
    thread = threading.Thread(target=sender._process_task_queue, args=(0,))
    thread.start()
    try:
        assert full.wait(2)
        assert not _closes_reusably(session, rid)
        if ctx is not None:
            assert ctx.close()
        recovered.set()
        assert flushed.wait(2)
        assert not delivered.is_set()
        session._next_cancel_retry = 0
        transceiver = object.__new__(KvCacheTransceiverV2)
        transceiver._init_receive_cancellation_state()
        transceiver._transfer_worker = Mock()
        transceiver._recv_sessions = {rid: session}
        transceiver._recv_reqs = {rid: object()}
        transceiver._send_sessions = {}
        transceiver._send_reqs = {}
        with pytest.raises(RuntimeError, match="session close refused"):
            transceiver.prepare_shutdown()
        assert delivered.wait(2)
        if aux:
            Receiver._process_aux_agent_result(receiver, b"", results.pop())
        else:
            Receiver._process_kv_agent_result(receiver, b"", results.pop())
        transceiver.prepare_shutdown()
        assert _closes_reusably(session, rid)
    finally:
        tasks.put(None)
        thread.join(2)


@pytest.mark.cpu_only
def test_bounce_pieces_after_a_session_error_settle_once_and_admit_nothing():
    rid = 139
    sender, ctx = _make_bounce_ctx(rid)
    for _ in range(2):
        ctx.send(_sole_piece(is_last=False))
    ctx.set_exception("an unrelated peer failed")
    dealer = Mock()
    sender._get_result_dealer = Mock(return_value=dealer)
    for slice_id in range(2):
        sender._deliver_kv_to_agent(
            SimpleNamespace(
                src_ptrs=np.zeros(0),
                dst_ptrs=np.zeros(0),
                sizes=np.zeros(0),
                task=ctx.kv_tasks[slice_id],
                unique_rid=rid,
                slice_id=slice_id,
                receiver_slice_id=0,
                peer_rank=0,
                peer_endpoint="0",
                requires_destination_drain=True,
                sleep_aware=False,
                kv_result_report_token=_KV_RESULT_REPORT_TOKEN,
            )
        )

    sent = [call.args[0] for call in dealer.send.call_args_list]
    assert [_kv_result_code(message) for message in sent] == [AgentResult.NOT_SUBMITTED]
    assert ctx._kv_settled_peer_ranks == {0}


@pytest.mark.cpu_only
def test_unchanged_failing_descriptor_rebuilds_the_agent_once(monkeypatch):
    sender = _make_owned_sender()
    sender._enforce_physical_ownership = False
    sender._admission_lock = threading.Lock()
    sender._agent_failed = False
    sender._agent_generation = 0
    sender._peer_transfer_counts = {}
    sender._remote_agent_descriptors = {}
    recoveries = []

    def recover(generation):
        # Model a completed rebuild: a fresh agent generation reopens admission.
        recoveries.append(generation)
        sender._agent_generation += 1
        sender._agent_failed = False

    sender._recover_agent = recover

    def load(name, descriptor):
        if name == "a0":
            raise RuntimeError("NIXL_ERR_INVALID_PARAM")
        sender._remote_agent_descriptors[name] = descriptor

    sender._agent = Mock()
    sender._agent.load_remote_agent.side_effect = load
    now = time.monotonic()
    monkeypatch.setattr(transfer_mod.time, "monotonic", lambda: now)
    sender._deferred_remote_agents["a0"] = (b"stale", 0.0)

    for _ in range(3 * transfer_mod._PEER_LOAD_ATTEMPTS_BEFORE_RECOVERY):
        with sender._loaded_remote_agents_lock:
            sender._load_deferred_peer_locked("a0")
        now += 1.1
    assert recoveries == [0]

    # A healthy peer keeps loading and the agent stays available.
    sender._deferred_remote_agents["b0"] = (b"healthy", 0.0)
    with sender._loaded_remote_agents_lock:
        sender._load_deferred_peer_locked("b0")
    assert "b0" in sender._loaded_remote_agents
    assert not sender._agent_failed

    # A new descriptor from the same peer is new evidence and may rebuild again.
    sender._deferred_remote_agents["a0"] = (b"fresh", 0.0)
    for _ in range(transfer_mod._PEER_LOAD_ATTEMPTS_BEFORE_RECOVERY):
        with sender._loaded_remote_agents_lock:
            sender._load_deferred_peer_locked("a0")
        now += 1.1
    assert recoveries == [0, 1]


@pytest.mark.cpu_only
@pytest.mark.parametrize("aux", [False, True])
def test_retiring_a_failed_bounce_session_settles_a_peer_whose_write_is_still_queued(
    monkeypatch, aux
):
    rid = 301
    ranks = (0, 1, 2) if aux else (0, 1)
    sender, ctx = _make_bounce_ctx(rid, aux=aux, ranks=ranks)
    ctx.send(_sole_piece())
    sender._agent = SimpleNamespace(name="ctx", bounce_enabled=True)
    dealer = _capture_bounce_results(sender, monkeypatch)

    def submit(task, peer_rank, *_args, **_kwargs):
        with ctx.lock:
            transfer_mod._admit_kv_write_locked(ctx, task, peer_rank)
        return (True, None) if peer_rank == 2 else (False, "err")

    sender._submit_transfer = submit
    if aux:
        # The first peer completed KV before another peer failed, ahead of send_aux().
        sender._deliver_kv_to_agent(_bounce_kv_write_meta(ctx, rid, 2, expected_transfers=3))
    sender._deliver_kv_to_agent(_bounce_kv_write_meta(ctx, rid, 0, expected_transfers=len(ranks)))
    assert ctx.wait_complete(blocking=False) == WaitResult.FAILED
    assert ctx.close()
    # Peer 1's write is still queued on another worker; retirement settled it.
    queued = [item for item in list(sender._send_task_queues[0].queue) if isinstance(item, tuple)]
    [(endpoint, unsubmitted)] = [
        (ep, msg) for ep, msg in queued if msg[0] == MessageType.KV_AGENT_RESULT
    ]
    assert endpoint == "1" and _kv_result_code(unsubmitted) == AgentResult.NOT_SUBMITTED
    if aux:
        for peer, result in zip(("2", "0"), dealer.send.call_args_list, strict=True):
            receiver, session = _make_one_writer_bounce_rx(rid, aux=True)
            Receiver._process_kv_agent_result(receiver, b"", result.args[0])
            session.cancel()
            assert not _closes_reusably(session, rid)
            [refusal] = [msg for ep, msg in queued if ep == peer]
            assert refusal[0] == MessageType.AUX_AGENT_RESULT and refusal[3] == b"FAILED"
            Receiver._process_aux_agent_result(receiver, b"", refusal)
            assert _closes_reusably(session, rid)
    dealer.reset_mock()
    sender._deliver_kv_to_agent(_bounce_kv_write_meta(ctx, rid, 1))
    # The queued piece finds no session, writes nothing and repeats the evidence.
    assert [_kv_result_code(call.args[0]) for call in dealer.send.call_args_list] == [
        AgentResult.NOT_SUBMITTED
    ]

    receiver, session = _make_one_writer_bounce_rx(rid, aux=aux)
    Receiver._process_kv_agent_result(receiver, b"", unsubmitted)
    Receiver._process_kv_agent_result(receiver, b"", dealer.send.call_args.args[0])
    assert _closes_reusably(session, rid)


@pytest.mark.cpu_only
def test_kv_no_submission_also_settles_the_peers_unstarted_aux(monkeypatch):
    rid = 401
    sender, ctx = _make_bounce_ctx(rid, aux=True)
    sender._agent = SimpleNamespace(name="ctx", bounce_enabled=True)
    ctx.send(_sole_piece())
    aux_task = ctx.send_aux()
    dealer = _capture_bounce_results(sender, monkeypatch)

    def refuse(*_args, **_kwargs):
        raise transfer_mod._TransferNotSubmittedError("rejected before backend submission")

    sender._submit_transfer = refuse
    meta = _bounce_kv_write_meta(ctx, rid, 0, expected_transfers=1)
    sender._deliver_kv_to_agent(meta)
    kv_sent = [call.args[0] for call in dealer.send.call_args_list]
    assert [message[0] for message in kv_sent] == [
        MessageType.AUX_AGENT_RESULT,
        MessageType.KV_AGENT_RESULT,
    ]
    assert _kv_result_code(kv_sent[1]) is AgentResult.NOT_SUBMITTED

    receiver, session = _make_one_writer_bounce_rx(rid, aux=True)
    Receiver._process_aux_agent_result(receiver, b"", kv_sent[0])
    Receiver._process_kv_agent_result(receiver, b"", kv_sent[1])
    assert _closes_reusably(session, rid)
    # The queued AUX write behind it was claimed and never reaches the backend.
    submitted = []
    sender._submit_transfer = lambda _task, peer, *_a, **_k: submitted.append(peer) or (True, None)
    dealer.reset_mock()
    sender._deliver_aux_to_agent(_bounce_aux_write_meta(aux_task, rid))
    assert submitted == []
    dealer.send.assert_not_called()


@pytest.mark.cpu_only
def test_held_bounce_aux_defers_its_peers_kv_settlement_until_drained(monkeypatch):
    rid = 501
    sender, ctx = _make_bounce_ctx(rid, aux=True)
    sender._agent = SimpleNamespace(name="ctx", bounce_enabled=True)
    ctx.send(_sole_piece())
    # A late publication can put the AUX write ahead of the peer's KV write.
    aux_task = ctx.send_aux()
    dealer = _capture_bounce_results(sender, monkeypatch)
    status = Mock()
    status.wait_for_bounce_scatter_drain.return_value = False

    def undrained(*_args, **_kwargs):
        raise transfer_mod._DestinationDrainUnproven("scatter outstanding", status)

    sender._submit_transfer = undrained
    sender._deliver_aux_to_agent(_bounce_aux_write_meta(aux_task, rid))
    assert ctx.close()
    receiver, session = _make_one_writer_bounce_rx(rid, aux=True)

    def deliver():
        _deliver_ctx_evidence(sender, receiver)
        for call in dealer.send.call_args_list:
            message = call.args[0]
            if message[0] == MessageType.KV_AGENT_RESULT:
                Receiver._process_kv_agent_result(receiver, b"", message)
            else:
                Receiver._process_aux_agent_result(receiver, b"", message)
        dealer.reset_mock()

    deliver()
    sender._poll_in_doubt_transfers(0)
    deliver()
    assert not _closes_reusably(session, rid)

    status.wait_for_bounce_scatter_drain.return_value = True
    sender._poll_in_doubt_transfers(0)
    deliver()
    assert _closes_reusably(session, rid)
    assert ctx._kv_settled_peer_ranks == {0}


@pytest.mark.cpu_only
def test_peer_load_failures_wait_for_receives_before_rebuilding_the_agent(monkeypatch):
    sender = _make_owned_sender()
    sender._enforce_physical_ownership = False
    sender._admission_lock = threading.Lock()
    sender._agent_failed = False
    sender._agent_generation = 0
    sender._peer_transfer_counts = {}
    sender._recover_agent = Mock()
    race = queue.Queue()
    receiver = object.__new__(Receiver)
    sessions_lock = _TrackingLock(race)
    receiver._sessions_lock = sessions_lock
    receiver._sessions = {0: object()}
    receiver._pre_cancelled_rids = {}
    receiver._shutdown = False
    receiver._recovery_sender = lambda: sender

    class LateReceive:
        disagg_request_id = 1

    late_receive = LateReceive()
    admissions = queue.Queue()

    def admit_second_peer():
        sessions_lock.tracked_thread_id = threading.get_ident()
        try:
            receiver.setup_session(late_receive)
        except transfer_mod.ReceiveAdmissionFenced:
            admissions.put("fenced")
        else:
            admissions.put("admitted")

    def admit_then_fence(fence):
        # Another peer's receive asks for admission once no receive is live.
        thread = threading.Thread(target=admit_second_peer, daemon=True)
        thread.start()
        assert race.get(timeout=5) == "blocked"
        fence()
        admissions.put(thread)

    setattr(
        sender,
        "_fence_unless_receiving",
        lambda fence: receiver.run_without_live_sessions(lambda: admit_then_fence(fence)),
    )
    sender._agent = Mock()
    sender._agent.load_remote_agent.side_effect = RuntimeError("NIXL_ERR_INVALID_PARAM")
    now = time.monotonic()
    monkeypatch.setattr(transfer_mod.time, "monotonic", lambda: now)
    sender._deferred_remote_agents["a0"] = (b"stale", 0.0)

    for _ in range(2 * transfer_mod._PEER_LOAD_ATTEMPTS_BEFORE_RECOVERY):
        with sender._loaded_remote_agents_lock:
            sender._load_deferred_peer_locked("a0")
        now += 1.1
    # Sends to healthy peers stay available while a rebuild could not run.
    sender._recover_agent.assert_not_called()
    assert not sender._agent_failed

    receiver._sessions.clear()
    sender._sleep_fenced = True
    sender._agent.load_remote_agent.reset_mock()
    with sender._loaded_remote_agents_lock:
        sender._load_deferred_peer_locked("a0")
    sender._agent.load_remote_agent.assert_not_called()
    sender._recover_agent.assert_not_called()
    assert not sender._agent_failed
    sender._sleep_fenced = False
    with sender._loaded_remote_agents_lock:
        sender._load_deferred_peer_locked("a0")
    sender._recover_agent.assert_called_once_with(0)
    assert sender._agent_failed
    thread = admissions.get_nowait()
    thread.join(timeout=5)
    assert admissions.get_nowait() == "fenced"
    assert receiver._sessions == {}


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "recovery_at", ["send", "poll", "cancel", "idle", "last_reply", "deadline"]
)
def test_registration_raced_by_agent_recovery(monkeypatch, recovery_at: str) -> None:
    sender = SimpleNamespace(_agent_generation=0)
    rank_info = SimpleNamespace(transfer_engine_info=b"agent-0")
    rank_info.to_bytes = lambda: rank_info.transfer_engine_info
    receiver = _make_owned_receiver()
    receiver._recovery_sender = lambda: sender
    receiver._registrar = Mock(self_rank_info=rank_info)
    receiver._incompatible_peers = {}
    receiver._sender_ep_instance_map = {}
    receiver._registrations = {}
    receiver._rank_info_auth_key = None
    receiver._rank_info_timeout_s = 60.0
    sender_info = SimpleNamespace(sender_endpoints=["ctx0", "ctx1"], page_table=None)
    registrations = {"ctx0": [], "ctx1": []}

    def recover():
        with receiver._sessions_lock:
            rank_info.transfer_engine_info = b"agent-1"
            receiver._sender_ep_instance_map.clear()
            sender._agent_generation += 1

    def make_messenger(*, mode, endpoint=None):
        if endpoint == "ctx-info":
            messenger = Mock()
            messenger.receive.return_value = [b"rank-info"]
            return messenger

        def send(message):
            registrations[endpoint].append(message[1])
            if recovery_at == "send" and registrations == {"ctx0": [b"agent-0"], "ctx1": []}:
                recover()

        return SimpleNamespace(
            endpoint=endpoint,
            send=send,
            receive=lambda timeout_ms=None: [transfer_mod.MessageType.REGISTER_RANK_INFO_ACK],
            stop=lambda: None,
        )

    monkeypatch.setattr(transfer_mod, "ZMQMessenger", make_messenger)

    def receive_replies(
        dealers: Iterable[ZMQMessenger], *, deadline: float, blocking: Callable[[], bool]
    ) -> Iterator[tuple[str, list[bytes]] | None]:
        if sender._agent_generation == 0:
            yield "ctx0", [MessageType.REGISTER_RANK_INFO_RETRYABLE_ERROR]
            if recovery_at in ("poll", "cancel", "idle"):
                yield None
                yield None
                yield "ctx1", [MessageType.REGISTER_RANK_INFO_ERROR]
            else:
                yield "ctx1", [MessageType.REGISTER_RANK_INFO_ACK]
                recover()
                if recovery_at == "deadline":
                    monkeypatch.setattr(transfer_mod, "time", Mock(monotonic=lambda: deadline))
            return
        for dealer in dealers:
            yield dealer.endpoint, dealer.receive()

    monkeypatch.setattr(transfer_mod, "receive_ready_replies", receive_replies)
    monkeypatch.setattr(transfer_mod.RankInfo, "from_bytes", Mock(return_value=sender_info))
    monkeypatch.setattr(transfer_mod, "validate_protocol_version", Mock())
    params = DisaggregatedParams(ctx_info_endpoint="ctx-info")

    if recovery_at in ("poll", "cancel", "idle"):
        registration = receiver.begin_rank_info(params)
        assert registration is not None
        assert not registration.poll()
        assert registration.error is not None
        if recovery_at != "poll":
            registration.release()
        recover()
        if recovery_at == "idle":
            receiver.drain_rank_info_replies()
            receiver.drain_rank_info_replies()
            assert not receiver._registrations
            assert not receiver._sender_ep_instance_map
            assert registrations == {"ctx0": [b"agent-0"], "ctx1": [b"agent-0"]}
            assert receiver._get_sender_info(params) is sender_info
        else:
            if recovery_at == "cancel":
                registration = receiver.begin_rank_info(params)
                assert registration is not None
            try:
                # CTX still owes one old reply. The replacement must not overtake it.
                assert not registration.poll()
                assert registration.error is None
                assert registrations == {"ctx0": [b"agent-0"], "ctx1": [b"agent-0"]}
                assert not receiver._sender_ep_instance_map
                assert registration.poll()
                assert registration.error is None
            finally:
                registration.release()
    elif recovery_at == "deadline":
        with pytest.raises(transfer_mod.PeerRegistrationError, match="timed out"):
            receiver._get_sender_info(params)
        assert registrations == {"ctx0": [b"agent-0"], "ctx1": [b"agent-0"]}
        assert not receiver._sender_ep_instance_map
        return
    else:
        assert receiver._get_sender_info(params) is sender_info
    # Both context ranks hold the recovered descriptor before any write is requested.
    assert registrations == {"ctx0": [b"agent-0", b"agent-1"], "ctx1": [b"agent-0", b"agent-1"]}
    assert receiver._sender_ep_instance_map["ctx-info"] is sender_info
    assert not receiver._incompatible_peers


@pytest.mark.cpu_only
def test_bounce_registration_fast_path_sends_routed_ack_without_reload(monkeypatch):
    sender = _make_legacy_sender()
    sender._device_id = 0
    sender._registrar = Mock()
    sender._messenger = Mock()
    sender._agent = Mock(bounce_enabled=True)
    sender._fabric = Mock()
    sender._agent.peer_supports_bounce.return_value = True
    sender._loaded_remote_agents.add("gen2")
    sender._remote_agent_descriptors = {"gen2": b"descriptor"}
    sender._peer_transfer_counts = {}
    sender._agent_failed = False
    sender._rank_info_auth_key = b"test-key"
    sender._messenger.endpoint = "tcp://127.0.0.1:5555"
    peer = SimpleNamespace(
        instance_name="gen",
        instance_rank=2,
        transfer_engine_info=b"descriptor",
        fabric_export=b"fabric-export",
    )
    monkeypatch.setattr(transfer_mod.torch.cuda, "set_device", Mock())
    monkeypatch.setattr(transfer_mod.cudart, "cudaSetDevice", Mock(return_value=0))
    monkeypatch.setattr(transfer_mod, "CUASSERT", Mock())
    monkeypatch.setattr(transfer_mod.RankInfo, "from_bytes", Mock(return_value=peer))

    sender._register_peer_rank(b"route-1", [transfer_mod.MessageType.REGISTER_RANK_INFO, b"rank"])

    sender._fabric.add_peer.assert_called_once_with("gen2", b"fabric-export")
    sender._agent.load_remote_agent.assert_not_called()
    sender._messenger.send.assert_called_once_with(
        [b"route-1", transfer_mod.MessageType.REGISTER_RANK_INFO_ACK]
    )

    peer.transfer_engine_info = b"remapped"
    proof = transfer_mod.PeerBindingRefresh.proof(
        sender._rank_info_auth_key, sender.endpoint, b"updated", 1
    )
    message = [transfer_mod.MessageType.REGISTER_RANK_INFO, b"updated", proof]
    sender._register_peer_rank(b"route-2", [message[0], b"tampered", proof])
    sender._messenger.send.assert_called_with(
        [b"route-2", transfer_mod.MessageType.REGISTER_RANK_INFO_ERROR]
    )
    sender._register_peer_rank(b"unsupported", message)
    sender._messenger.send.assert_called_with(
        [b"unsupported", transfer_mod.MessageType.REGISTER_RANK_INFO_ERROR]
    )
    assert sender._registrar.register.call_count == 1

    sender._peer_refresh_enabled = True
    sender._peer_transfer_counts["gen2"] = 1
    sender._register_peer_rank(b"route-3", message)
    sender._messenger.send.assert_called_with(
        [b"route-3", transfer_mod.MessageType.REGISTER_RANK_INFO_RETRYABLE_ERROR]
    )
    sender._agent.invalidate_remote_agent.assert_not_called()
    sender._agent.load_remote_agent.assert_not_called()

    sender._peer_transfer_counts.clear()
    with monkeypatch.context() as patch:
        patch.setattr("resource.getrlimit", lambda _: (32, 32))
        sender._register_peer_rank(b"pressure", message)
        sender._messenger.send.assert_called_with(
            [b"pressure", transfer_mod.MessageType.REGISTER_RANK_INFO_RETRYABLE_ERROR]
        )
        sender._agent.invalidate_remote_agent.assert_not_called()
        assert sender._peer_kv_bindings.accepts("gen2", 0, b"descriptor")
        assert sender._registrar.register.call_count == 1
    sender._deferred_remote_agents["gen2"] = (b"descriptor", 0.0)
    sender._register_peer_rank(b"route-4", message)
    sender._messenger.send.assert_called_with(
        [b"route-4", transfer_mod.MessageType.REGISTER_RANK_INFO_REFRESH_ACK]
    )
    # Replaying a lost ACK needs no new connection, even under FD pressure.
    monkeypatch.setattr("resource.getrlimit", lambda _: (32, 32))
    sender._register_peer_rank(b"route-5", message)
    sender._messenger.send.assert_called_with(
        [b"route-5", transfer_mod.MessageType.REGISTER_RANK_INFO_REFRESH_ACK]
    )
    sender._agent.invalidate_remote_agent.assert_called_once_with("gen2")
    sender._agent.load_remote_agent.assert_called_once_with("gen2", b"remapped")
    assert not sender._deferred_remote_agents


@pytest.mark.cpu_only
@pytest.mark.parametrize("tagged", [False, True])
def test_retired_bounce_aux_skips_duplicate_but_replays_on_cancel(tagged):
    rid = 142
    sender, ctx = _make_bounce_ctx(rid, aux=True)
    info = sender._get_req_info(rid)[0]
    info.sleep_aware = tagged
    meta = _bounce_aux_write_meta(ctx.send_aux(), rid)
    meta.requires_destination_drain = True
    meta.sleep_aware = tagged
    ctx._kv_settled_peer_ranks.add(0)
    dealer = Mock()
    sender._get_result_dealer = Mock(return_value=dealer)
    assert ctx.close()
    tasks = sender._send_task_queues[0]
    original = tasks.get_nowait()
    assert original[1][0] == MessageType.AUX_AGENT_RESULT

    sender._deliver_aux_to_agent(meta)
    assert meta.task.is_done
    dealer.send.assert_not_called()
    assert tasks.empty()

    cancel = [MessageType.CANCEL_SESSION, str(rid).encode(), b"gen", b"0"]
    if tagged:
        sender._registrar.self_rank_info = SimpleNamespace(instance_name="ctx", instance_rank=0)
        cancel.extend([b"ctx", _KV_RESULT_REPORT_TOKEN])
    sender._handle_cancel_session(cancel)
    assert isinstance(tasks.get_nowait(), transfer_mod._SessionQuiescence)
    assert tasks.get_nowait() == original
    assert tasks.empty()

    # A different publication still needs the missing-session fallback.
    meta.kv_result_report_token = b"another-token-01"
    sender._deliver_aux_to_agent(meta)
    dealer.send.assert_called_once()
    assert dealer.send.call_args.args[0][4] == meta.kv_result_report_token


@pytest.mark.cpu_only
@pytest.mark.parametrize("drained_failure,aux", [(False, False), (True, False), (True, True)])
def test_lost_bounce_result_lets_retirement_settle_the_peer(monkeypatch, drained_failure, aux):
    rid = 141
    sender, ctx = _make_bounce_ctx(rid, aux=aux)
    ctx.send(_sole_piece())
    dealer = _capture_bounce_results(sender, monkeypatch)

    sender._agent = Mock()
    sender._fabric = None

    def interrupt(message):
        if drained_failure:
            assert ctx.close()
        raise ConnectionError("result socket closed")

    dealer.send.side_effect = interrupt

    def admit(task, peer_rank, *_args, **_kwargs):
        with ctx.lock:
            transfer_mod._admit_kv_write_locked(ctx, task, peer_rank)
        return not drained_failure, None

    sender._submit_transfer = admit
    meta = _bounce_kv_write_meta(ctx, rid, 0, expected_transfers=1)
    with pytest.raises(ConnectionError):
        sender._deliver_kv_to_agent(meta)
    assert not ctx._kv_writing_peer_ranks

    if drained_failure:
        receiver, session = _make_one_writer_bounce_rx(rid, aux=aux)
        assert session.cancel()
        tasks = sender._send_task_queues[0]
        if aux:
            # Drop the first AUX refusal as well. Cancellation must replay both results.
            endpoint, refusal = tasks.get_nowait()
            assert endpoint == "0" and refusal[0] == MessageType.AUX_AGENT_RESULT
            assert refusal[3] == b"FAILED"
        assert tasks.empty()
        sender._handle_cancel_session([MessageType.CANCEL_SESSION, str(rid).encode(), b"gen", b"0"])
        expected = [MessageType.SESSION_QUIESCED, MessageType.KV_AGENT_RESULT]
        if aux:
            expected.append(MessageType.AUX_AGENT_RESULT)
        assert _deliver_ctx_evidence(sender, receiver) == expected
        assert session._kv_tasks[0]._drained_writers == {0}
        assert _closes_reusably(session, rid)
        return

    ctx.kv_tasks[0].fail(RuntimeError("result delivery failed"))
    assert ctx.close()
    queued = [item for item in list(sender._send_task_queues[0].queue) if isinstance(item, tuple)]
    assert [_kv_result_code(message) for _, message in queued] == [AgentResult.NOT_SUBMITTED]


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "posted_members, interrupt", [(0, None), (1, None), (0, "legacy"), (0, "sleep")]
)
def test_bounce_writer_settles_a_transfer_whose_creation_failed_before_posting(
    monkeypatch, posted_members, interrupt
):
    rid = 151
    sender, ctx = _make_bounce_ctx(rid)
    ctx.send(_sole_piece())
    posted = Mock()
    posted.wait.return_value = True
    sender._agent = Mock(bounce_enabled=True)
    sender._agent.check_remote_descs.return_value = True
    sender._agent.submit_transfer_requests.side_effect = [posted] * posted_members + [
        RuntimeError("createXferReq failed")
    ]
    dealer = Mock()
    sender._get_result_dealer = Mock(return_value=dealer)
    member = Mock(op=transfer_mod.TransferOp.WRITE, remote_name="gen")
    group = transfer_mod._TransferRequestGroup((member, member))
    monkeypatch.setattr(transfer_mod.Sender, "_make_agent_request", lambda *_a, **_k: group)
    meta = _bounce_kv_write_meta(ctx, rid, 0, expected_transfers=1)

    if interrupt:
        meta.sleep_aware = interrupt == "sleep"
        cancel = [MessageType.CANCEL_SESSION, str(rid).encode(), b"gen", b"0"]
        if meta.sleep_aware:
            sender._registrar.self_rank_info = SimpleNamespace(instance_name="ctx", instance_rank=0)
            cancel.extend([b"ctx", _KV_RESULT_REPORT_TOKEN])

        def fence_before_delivery(message):
            assert _kv_result_code(message) == AgentResult.NOT_SUBMITTED
            assert ctx.close()
            sender._sleep_fenced = True
            raise transfer_mod.zmq.Again()

        dealer.send.side_effect = fence_before_delivery
        with pytest.raises(transfer_mod.zmq.Again):
            sender._deliver_kv_to_agent(meta)
        sender._sleep_fenced = False
        receiver, session = _make_one_writer_bounce_rx(rid, aux=False)
        assert session.cancel()
        sender._handle_cancel_session(cancel)
        tasks = sender._send_task_queues[0]
        assert isinstance(tasks.get_nowait(), transfer_mod._SessionQuiescence)
        session.process_session_quiesced(0)
        assert not _closes_reusably(session, rid)
        endpoint, replay = tasks.get_nowait()
        assert endpoint == "0" and replay == dealer.send.call_args.args[0]
        Receiver._process_kv_agent_result(receiver, b"", replay)
        assert _closes_reusably(session, rid)
        return
    if posted_members:
        with pytest.raises(RuntimeError, match="createXferReq"):
            sender._deliver_kv_to_agent(meta)
    else:
        sender._deliver_kv_to_agent(meta)

    sent = [call.args[0] for call in dealer.send.call_args_list]
    receiver, session = _make_one_writer_bounce_rx(rid, aux=False)
    for message in sent:
        Receiver._process_kv_agent_result(receiver, b"", message)
    reusable = _closes_reusably(session, rid)
    if posted_members:
        # A posted group member may still access the destination.
        assert sent == []
        assert ctx._kv_writing_peer_ranks == {0}
        assert not reusable
    else:
        assert [_kv_result_code(message) for message in sent] == [AgentResult.NOT_SUBMITTED]
        assert ctx._kv_settled_peer_ranks == {0}
        assert reusable


@pytest.mark.cpu_only
def test_sleep_rollback_cannot_block_publication_on_a_full_dealer():
    receiver = _make_owned_receiver()
    receiver._shutdown = True
    tracker = receiver._sleep_tracker = SleepWriterTracker()
    # An unbound inproc peer cannot drain the queue or reconnect during the test.
    with ZMQMessenger("DEALER", "inproc://disconnected-writer") as dealer:
        receiver._dealers = {dealer.endpoint: dealer}
        socket = dealer._socket
        # Bound the regression itself if a blocking send is reintroduced.
        socket.setsockopt(transfer_mod.zmq.SNDTIMEO, 1000)
        tracker.track(
            {(42, 0): {(transfer_mod.WriteMetaType.KV, b"token")}}, ("gen", 0), {dealer.endpoint}
        )
        for _ in range(socket.getsockopt(transfer_mod.zmq.SNDHWM)):
            tracker.retry(receiver, force=True)
        assert not socket.poll(0, transfer_mod.zmq.POLLOUT)
        with pytest.raises(RuntimeError, match="retirement unconfirmed"):
            tracker.wait_for_retirement(receiver, time.monotonic())
        with pytest.raises(transfer_mod._RequestNotSent, match="queue full or busy"):
            receiver._request_sender_data(dealer.endpoint, b"request", b"token", writer=("ctx", 0))
        assert not receiver.send_cancel_to_senders(43, {dealer.endpoint})
        assert set(tracker.pending) == {(42, 0)}


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    "failure",
    [
        "send",
        "connect",
        "full_first",
        "full_second",
        "sleep_first",
        "sleep_second",
        "sleep_shutdown",
    ],
)
def test_interrupted_request_fan_out_stops_awaiting_only_unasked_writers(failure):
    rid = 152
    receiver = _make_owned_receiver()
    receiver._enforce_physical_ownership = False
    sleep = failure.startswith("sleep")
    backpressure = sleep or failure.startswith("full")
    first = failure.endswith("_first")
    receiver._agent = SimpleNamespace(bounce_enabled=not backpressure)
    receiver._build_recv_req_info = Mock(
        return_value=SimpleNamespace(unique_rid=rid, slice_id=0, to_bytes=Mock(return_value=b""))
    )
    receiver._registrar = SimpleNamespace(
        get_peer_overlap=Mock(return_value=SimpleNamespace(ranks=[0, 1, 2])),
        self_rank_info=SimpleNamespace(instance_name="gen", instance_rank=0),
    )
    receiver._get_sender_info = Mock(
        return_value=SimpleNamespace(
            instance_name="ctx", sender_endpoints=["ctx0", "ctx1", "ctx2"], dp_size=1
        )
    )
    asked = []

    def request_sender_data(endpoint: str, _payload: bytes, _token: bytes) -> None:
        asked.append(endpoint)
        if endpoint == "ctx1":
            if failure == "connect":
                raise transfer_mod._RequestNotSent("REQUEST_DATA send interrupted")
            raise RuntimeError("REQUEST_DATA send interrupted")

    if backpressure:
        receiver._sleep_tracker = SleepWriterTracker() if sleep else None
        receiver._dealers = {}
        receiver._registrations = {}

        def dealer(endpoint):
            asked.append(endpoint)
            messenger = receiver._dealers[endpoint] = Mock()
            if endpoint == ("ctx0" if first else "ctx1"):
                messenger.send.side_effect = transfer_mod.zmq.Again()
                messenger.try_send.return_value = False
            return messenger

        receiver._get_or_connect_dealer = dealer
    else:
        receiver._request_sender_data = request_sender_data
    session = RxSession(
        request_id=rid,
        params=DisaggregatedParams(disagg_request_id=rid, ctx_dp_rank=0),
        receiver=receiver,
        prompt_embeds_digest=None,
    )
    with pytest.raises(
        RuntimeError, match="queue full" if backpressure else "send interrupted"
    ) as raised:
        session.receive(_sole_piece())
    session.fail_admission(raised.value)
    if sleep:
        assert session.capture_cancel_targets() == (set() if first else {"ctx0"})
        assert KvCacheTransceiverV2._retirement_blocked(session) == (not first)
        if failure == "sleep_shutdown":
            receiver._sender_ep_instance_map = {}
            token = session.writer_token(0)
            refusal = transfer_mod._make_kv_result_msg(
                0, rid, 0, True, AgentResult.NOT_SUBMITTED, kv_result_report_token=token
            )
            receiver._dealers["ctx0"].try_receive.side_effect = [refusal, None]
            transceiver = object.__new__(KvCacheTransceiverV2)
            transceiver._agent_recovery = True
            sender = Mock(_retirement_timeout_s=0.5)
            transceiver._transfer_worker = SimpleNamespace(
                _sender=sender, drain_rank_info_replies=receiver.drain_rank_info_replies
            )
            transceiver._close_session_or_raise(session, rid, "shutdown")
            sender._fail_agent_recovery.assert_not_called()
            assert not receiver._sessions and not receiver._sleep_tracker
            return
        if not first:
            # Keep the live session open until its only published writer responds.
            with ZMQMessenger("DEALER", "inproc://delayed-writer") as writer:
                receiver._dealers["ctx0"] = writer
                receiver._get_or_connect_dealer = receiver._dealers.__getitem__
                # Leave exactly two slots for one cancel and the next request.
                for _ in range(writer._socket.getsockopt(transfer_mod.zmq.SNDHWM) - 2):
                    assert writer.try_send([b"queued"])
                with writer._lock:
                    session.notify_cancel()
                assert receiver._sleep_tracker.cancels.live == {rid: {"ctx0"}}
                writer.try_send = Mock(wraps=writer.try_send)
                receiver.drain_rank_info_replies()
                writer.try_send.assert_called_once_with(
                    [
                        MessageType.CANCEL_SESSION,
                        b"152",
                        b"gen",
                        b"0",
                        b"ctx",
                        session._kv_tasks[0]._kv_result_report_tokens[0],
                    ]
                )
                assert not receiver._sleep_tracker.cancels.live
                session.notify_cancel()
                assert KvCacheTransceiverV2._retirement_blocked(session)
                receiver._request_sender_data("ctx0", b"next", b"token", writer=("ctx", 0))
                assert not writer._socket.poll(0, transfer_mod.zmq.POLLOUT)
                del receiver._dealers["ctx0"]
    elif backpressure:
        if not first:
            receiver._get_or_connect_dealer = receiver._dealers.__getitem__
            writer = receiver._dealers["ctx0"]
            writer.try_send.reset_mock()
            for _ in range(2):
                session.notify_cancel({"ctx0"})
            writer.try_send.assert_called_once_with(
                [MessageType.CANCEL_SESSION, b"152", b"gen", b"0"], wait_for_lock=True
            )
        session.cancel_local()
        assert session.resources_drained() == first
        assert session.failed_receive_awaits_writers() == (not first)

    assert asked == (["ctx0"] if first else ["ctx0", "ctx1"])
    tokens = session._kv_tasks[0]._kv_result_report_tokens
    # Rank 1's request may have been queued before its send raised; a failed
    # connection proves it was never asked.
    awaited = () if first else (0, 1) if failure == "send" else (0,)
    assert set(tokens) == set(awaited)
    slot = _OneSlotAllocator(rid)
    for rank in awaited:
        slot.apply_reuse_decision(
            not KvCacheTransceiverV2._retirement_blocked(session) if sleep else session.close()
        )
        assert not slot.is_reusable
        session.process_kv_agent_result(rank, 0, True, AgentResult.SUCCESS, tokens[rank])
    if sleep:
        assert not KvCacheTransceiverV2._retirement_blocked(session)
    elif backpressure:
        assert session.resources_drained()
        assert not session.failed_receive_awaits_writers()
    slot.apply_reuse_decision(session.close())
    assert slot.is_reusable


@pytest.mark.cpu_only
@pytest.mark.parametrize("log_probs", [None, b"packed-logprobs"])
def test_aux_success_carries_first_token_logprobs(monkeypatch, log_probs) -> None:
    # The writer's auxiliary SUCCESS carries the logprobs pack_aux captured, if any.
    rid = 502
    sender, ctx = _make_bounce_ctx(rid, aux=True)
    sender._agent = SimpleNamespace(name="ctx", bounce_enabled=True)
    ctx._first_gen_log_probs = log_probs
    aux_task = ctx.send_aux()
    dealer = _capture_bounce_results(sender, monkeypatch)
    sender._submit_transfer = lambda *_a, **_k: (True, None)

    sender._deliver_aux_to_agent(_bounce_aux_write_meta(aux_task, rid))

    dealer.send.assert_called_once_with(
        transfer_mod._make_aux_result_msg(
            0,
            rid,
            AgentResult.SUCCESS,
            kv_result_report_token=_KV_RESULT_REPORT_TOKEN,
            first_gen_log_probs=log_probs,
        )
    )
