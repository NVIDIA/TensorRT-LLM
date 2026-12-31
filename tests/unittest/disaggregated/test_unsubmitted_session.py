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
"""Session acknowledgments preserve sender admission and physical-access ordering."""

import queue
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import msgpack
import numpy as np
import pytest

from tensorrt_llm._torch.disaggregation.base import CacheKind, TokenRange
from tensorrt_llm._torch.disaggregation.base.transfer import SessionStatus
from tensorrt_llm._torch.disaggregation.native import transfer as transfer_mod
from tensorrt_llm._torch.disaggregation.native.extent import Chunk
from tensorrt_llm._torch.disaggregation.native.retirement import RetirementWatchdog
from tensorrt_llm._torch.disaggregation.transceiver import KvCacheTransceiverV2
from tensorrt_llm.disaggregated_params import DisaggregatedParams, DisaggScheduleStyle

pytestmark = pytest.mark.cpu_only


_KV_RESULT_REPORT_TOKEN = b"report-token-123"


def _publish_report_tokens(session, ranks=range(16)):
    """Publish the per-writer report tokens that Receiver.dispatch_task mints."""
    for task in getattr(session, "_kv_tasks", []):
        task._kv_result_report_tokens = {int(r): _KV_RESULT_REPORT_TOKEN for r in ranks}


def _params() -> DisaggregatedParams:
    return DisaggregatedParams(
        disagg_request_id=401, schedule_style=DisaggScheduleStyle.GENERATION_FIRST
    )


def _sender(*, ownership: bool = True) -> transfer_mod.Sender:
    """Use real session/admission logic without network or backend endpoints."""
    sender = object.__new__(transfer_mod.Sender)
    sender._peer_kv_bindings = transfer_mod.PeerBindingRefresh()
    sender._enforce_physical_ownership = ownership
    sender._sessions_lock, sender._sessions = threading.Lock(), {}
    sender._pre_cancelled_rids = {}
    sender._routed_cancels = {}
    sender._retired_rids = {}
    sender._peer_requests_lock = threading.Lock()
    sender._peer_requests, sender._peer_requests_timestamps = {}, {}
    sender._shutdown, sender._shutdown_requested = True, False
    sender._retirement_watchdog = None
    sender._instance_rank = 7
    sender._num_threads = 1
    sender._send_task_queues = [queue.Queue()]
    sender._pending_settlements = [{}]
    sender._pending_session_quiescence = set()
    sender._expired_bounce_requests = {}
    sender._get_or_connect_thread_dealer = Mock(return_value=Mock())
    sender._ownership_poisoned = None
    sender._ownership_poison_lock = threading.Lock()
    sender._agent = Mock()
    sender._registrar = Mock()
    sender._registrar.get_peer_rank_info.return_value = SimpleNamespace(
        instance_name="gen", instance_rank=0, dp_rank=0, self_endpoint="tcp://gen:1234"
    )
    sender._registrar.get_peer_overlap.return_value = SimpleNamespace(ranks=[0])
    return sender


def _cancel(*, routing: bool = False) -> list[bytes]:
    message = [transfer_mod.MessageType.CANCEL_SESSION, b"401"]
    return message + [b"gen", b"0"] if routing else message


def _request_info() -> transfer_mod.RecvReqInfo:
    return transfer_mod.RecvReqInfo(
        sender_req_id=401,
        instance_name="gen",
        instance_rank=0,
        block_ids_per_layer_groups=[],
        unique_rid=401,
        aux_slot=3,
        slice_id=0,
    )


def _request_data() -> list[bytes]:
    return [
        transfer_mod.MessageType.REQUEST_DATA,
        _request_info().to_bytes(),
        _KV_RESULT_REPORT_TOKEN,
    ]


def _older_release_request_info_bytes(bounce_dst_base) -> bytes:
    """REQUEST_DATA payload of a generation server from before the Python bounce was removed."""
    fields = msgpack.unpackb(_request_info().to_bytes(), raw=False)
    fields["bounce_dst_base"] = bounce_dst_base
    return msgpack.packb(fields)


def _assert_session_ack(sender: transfer_mod.Sender) -> None:
    marker = sender._send_task_queues[0].get_nowait()
    assert isinstance(marker, transfer_mod._SessionQuiescence)
    assert sender._send_session_quiesced(marker)
    sender._get_or_connect_thread_dealer.assert_called_with("tcp://gen:1234")
    dealer = sender._get_or_connect_thread_dealer.return_value
    dealer.try_send.assert_called_once_with(
        [transfer_mod.MessageType.SESSION_QUIESCED, b"7", b"401"]
    )
    dealer.try_send.reset_mock()
    sender._agent.submit_transfer_requests.assert_not_called()


def _assert_no_session_ack(sender: transfer_mod.Sender) -> None:
    marker = sender._send_task_queues[0].get_nowait()
    assert isinstance(marker, transfer_mod._SessionQuiescence)
    assert not sender._send_session_quiesced(marker)
    sender._send_task_queues[0].put(marker)
    sender._get_or_connect_thread_dealer.return_value.try_send.assert_not_called()


@pytest.mark.parametrize("cancel_first", [False, True])
def test_pre_session_cancel_acknowledges_without_waiting_for_scheduler(cancel_first: bool) -> None:
    sender = _sender()
    if cancel_first:
        sender._handle_cancel_session(_cancel(routing=True))
        _assert_session_ack(sender)
    sender._respond_with_kv(b"gen", _request_data())
    if not cancel_first:
        sender._handle_cancel_session(_cancel(routing=True))
    _assert_session_ack(sender)
    assert not sender._sessions
    late = transfer_mod.TxSession(401, _params(), sender, prompt_embeds_digest=None)
    try:
        assert late.status is SessionStatus.CANCELLED
        if not cancel_first:
            # Saved gen-first metadata must not synthesize KV/AUX writer results.
            _assert_session_ack(sender)
        assert sender._send_task_queues[0].empty()
    finally:
        late.close()


def test_metadata_expiry_does_not_prevent_cancel_acknowledgment() -> None:
    sender = _sender()
    sender._respond_with_kv(b"gen", _request_data())
    sender._peer_requests_timestamps[401] = float("-inf")
    sender.sweep_stale_req_infos()
    assert sender._get_req_info(401) is None

    sender._handle_cancel_session(_cancel(routing=True))
    _assert_session_ack(sender)
    sender._respond_with_kv(b"gen", _request_data())
    _assert_session_ack(sender)
    assert not sender._sessions


@pytest.mark.parametrize("pending_settlement", [False, True])
@pytest.mark.parametrize("ack_fails_once", [False, True])
def test_worker_orders_session_ack_after_piece_reports(
    monkeypatch: pytest.MonkeyPatch, pending_settlement: bool, ack_fails_once: bool
) -> None:
    sender = _sender()
    sender._device_id, sender._thread_local = 0, threading.local()
    work_queue = sender._send_task_queues[0]
    result = transfer_mod._make_kv_result_msg(
        7,
        401,
        0,
        True,
        transfer_mod.AgentResult.SUCCESS,
        kv_result_report_token=_KV_RESULT_REPORT_TOKEN,
    )
    acknowledgement = [transfer_mod.MessageType.SESSION_QUIESCED, b"7", b"401"]
    sent, errors = [], queue.Queue()
    ack_attempts = 0
    pending_at_failure = set()
    acknowledged = threading.Event()

    def send(message: list[bytes]) -> bool:
        nonlocal ack_attempts
        if message == acknowledgement:
            ack_attempts += 1
            if ack_fails_once and ack_attempts == 1:
                pending_at_failure.update(sender._pending_session_quiescence)
                return False
        sent.append(message)
        if message == acknowledgement:
            acknowledged.set()
            work_queue.put(None)
        return True

    def run_worker() -> None:
        try:
            sender._process_task_queue(0)
        except Exception as error:
            errors.put(error)

    sender._get_or_connect_thread_dealer.return_value.send.side_effect = send
    sender._get_or_connect_thread_dealer.return_value.try_send.side_effect = send
    monkeypatch.setattr(transfer_mod.torch.cuda, "set_device", Mock())
    monkeypatch.setattr(transfer_mod.cudart, "cudaSetDevice", Mock(return_value=0))
    monkeypatch.setattr(transfer_mod, "CUASSERT", Mock())
    session = None
    if pending_settlement:
        session = transfer_mod.TxSession(401, _params(), sender, prompt_embeds_digest=None)
        task = transfer_mod.KVSendTask(Chunk([], [], TokenRange(0, 16), True), _params(), 0)
        task.bind_logical_outcomes(session._logical_outcomes)
        session.kv_tasks.append(task)
        assert task.begin_physical_operation(0)
        task.begin_backend_submission(0, object())
        task.record_backend_submission(0, Mock(is_completed=Mock(return_value=True)))
        task.mark_physical_operation_in_doubt(0)
        empty = np.empty(0, dtype=np.int64)
        meta = transfer_mod.WriteMeta(
            task,
            1,
            "gen",
            0,
            "tcp://gen:1234",
            401,
            empty,
            empty,
            empty,
            kv_result_report_token=_KV_RESULT_REPORT_TOKEN,
        )
        initial = transfer_mod._make_kv_result_msg(
            7,
            401,
            0,
            False,
            transfer_mod.AgentResult.IN_DOUBT,
            kv_result_report_token=_KV_RESULT_REPORT_TOKEN,
        )
        settled = transfer_mod._make_kv_result_msg(
            7,
            401,
            0,
            True,
            transfer_mod.AgentResult.FAILED_QUIESCED,
            kv_result_report_token=_KV_RESULT_REPORT_TOKEN,
        )
        sender._pending_settlements[0][(task, 0)] = transfer_mod._PendingSettlement(meta, initial)
        expected = [initial, settled, acknowledgement]
    else:
        work_queue.put(("tcp://gen:1234", result))
        expected = [result, acknowledgement]
    sender._handle_cancel_session(_cancel(routing=True))
    assert not sent, "the listener must not bypass earlier worker results"
    worker = threading.Thread(target=run_worker, daemon=True)
    worker.start()
    try:
        assert acknowledged.wait(5), "the worker did not deliver the session acknowledgment"
    finally:
        work_queue.put(None)
        worker.join(timeout=5)
    assert not worker.is_alive()
    if not errors.empty():
        raise errors.get_nowait()
    assert sent == expected
    assert ack_attempts == (2 if ack_fails_once else 1)
    if ack_fails_once:
        assert pending_at_failure == {transfer_mod._SessionQuiescence(401, 0, "tcp://gen:1234")}
    assert not sender._pending_session_quiescence
    assert not sender._pending_settlements[0]
    if session is not None:
        assert session.status is SessionStatus.CANCELLED
        assert session.resources_drained()
        assert session.close()
    sender._agent.submit_transfer_requests.assert_not_called()


def test_pre_session_cancel_remains_closed_after_late_session_cleanup() -> None:
    sender = _sender()
    sender._handle_cancel_session(_cancel())
    first = transfer_mod.TxSession(401, _params(), sender, prompt_embeds_digest=None)
    assert first.status is SessionStatus.CANCELLED
    assert first.close()

    second = transfer_mod.TxSession(401, _params(), sender, prompt_embeds_digest=None)
    try:
        assert second.status is SessionStatus.CANCELLED, (
            "session cleanup reopened cancelled admission"
        )
        assert second.resources_drained()
        sender._agent.submit_transfer_requests.assert_not_called()
    finally:
        second.close()


def test_existing_session_cancel_remains_closed_after_cleanup() -> None:
    sender = _sender()
    first = transfer_mod.TxSession(401, _params(), sender, prompt_embeds_digest=None)
    sender._handle_cancel_session(_cancel())
    assert first.status is SessionStatus.CANCELLED
    assert first.close()

    second = transfer_mod.TxSession(401, _params(), sender, prompt_embeds_digest=None)
    try:
        assert second.status is SessionStatus.CANCELLED
        assert second.cancelled_by_peer
        sender._agent.submit_transfer_requests.assert_not_called()
    finally:
        second.close()


@pytest.mark.parametrize("cancelled_by_peer", [False, True])
def test_repeated_cancel_preserves_first_origin(cancelled_by_peer: bool) -> None:
    sender = _sender()
    sender._pre_cancelled_rids[401] = cancelled_by_peer
    for _ in range(2):
        sender._handle_cancel_session(_cancel())
        session = transfer_mod.TxSession(401, _params(), sender, prompt_embeds_digest=None)
        try:
            assert session.status is SessionStatus.CANCELLED
            assert session.cancelled_by_peer is cancelled_by_peer
        finally:
            session.close()


def test_legacy_sender_still_consumes_pre_cancel_once() -> None:
    sender = _sender(ownership=False)
    sender._handle_cancel_session(_cancel())
    first = transfer_mod.TxSession(401, _params(), sender, prompt_embeds_digest=None)
    assert first.status is SessionStatus.CANCELLED
    assert first.cancelled_by_peer
    assert 401 not in sender._pre_cancelled_rids
    assert first.close()

    second = transfer_mod.TxSession(401, _params(), sender, prompt_embeds_digest=None)
    try:
        assert second.status is SessionStatus.INIT
    finally:
        second.close()


def test_metadata_expiry_does_not_remove_cancelled_admission_fence() -> None:
    sender = _sender()
    sender._handle_cancel_session(_cancel())
    sender._peer_requests[401] = {}
    sender._peer_requests_timestamps[401] = float("-inf")
    sender.sweep_stale_req_infos()
    assert sender._get_req_info(401) is None

    session = transfer_mod.TxSession(401, _params(), sender, prompt_embeds_digest=None)
    try:
        assert session.status is SessionStatus.CANCELLED
        assert sender._pre_cancelled_rids.get(401) is True
    finally:
        session.close()


def test_cancel_does_not_acknowledge_while_a_physical_write_is_unproven() -> None:
    sender = _sender()
    session = transfer_mod.TxSession(401, _params(), sender, prompt_embeds_digest=None)
    task = transfer_mod.SendTaskBase(_params())
    task.bind_logical_outcomes(session._logical_outcomes)
    session.kv_tasks.append(task)
    assert task.begin_physical_operation(0)
    request = object()
    task.begin_backend_submission(0, request)
    status = Mock(is_completed=Mock(return_value=False))
    task.record_backend_submission(0, status)
    task.mark_physical_operation_in_doubt(0)

    sender._handle_cancel_session(_cancel(routing=True))
    assert session.status is SessionStatus.CANCELLED
    assert not session.resources_drained()
    _assert_no_session_ack(sender)
    assert task._physical_operations[0].request is request
    assert task._physical_operations[0].status is status
    assert not session.close()
    with pytest.raises(RuntimeError):
        transfer_mod.TxSession(401, _params(), sender, prompt_embeds_digest=None)
    assert sender._get_session(401) is session
    assert task._physical_operations[0].request is request

    status.is_completed.return_value = True
    assert task.poll_in_doubt_physical_operation(0)
    _assert_session_ack(sender)
    assert session.close()


@pytest.mark.parametrize("piece", ["kv", "aux"])
@pytest.mark.parametrize("state", ["admitted", "submitting"])
def test_session_ack_waits_for_admitted_and_submitting_pieces(piece: str, state: str) -> None:
    sender = _sender()
    session = transfer_mod.TxSession(401, _params(), sender, prompt_embeds_digest=None)
    task = transfer_mod.SendTaskBase(_params())
    task.bind_logical_outcomes(session._logical_outcomes)
    if piece == "kv":
        session.kv_tasks.append(task)
    else:
        session.aux_task = task
    assert task.begin_physical_operation(0)
    if state == "submitting":
        task.begin_backend_submission(0, object())
    sender._handle_cancel_session(_cancel(routing=True))
    assert not session.resources_drained()
    _assert_no_session_ack(sender)
    if state == "admitted":
        task.retire_unsubmitted_physical_operation(0)
    else:
        task.record_backend_submission(0, Mock(is_completed=Mock(return_value=True)))
        assert task.retire_backend_done_physical_operation(0)
    _assert_session_ack(sender)
    assert session.close()


def test_cancel_wins_while_late_session_creation_waits_for_the_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sender = _sender()
    locked, creating = threading.Event(), threading.Event()
    created = queue.Queue()
    lookup = sender._get_session

    def get_session(rid: int) -> transfer_mod.TxSession | None:
        locked.set()
        assert creating.wait(5)
        return lookup(rid)

    def create_session() -> None:
        assert locked.wait(5)
        creating.set()
        created.put(transfer_mod.TxSession(401, _params(), sender, prompt_embeds_digest=None))

    monkeypatch.setattr(sender, "_get_session", get_session)
    thread = threading.Thread(target=create_session)
    thread.start()
    try:
        sender._handle_cancel_session(_cancel(routing=True))
        thread.join(timeout=5)
        assert not thread.is_alive()
        session = created.get_nowait()
        assert session.status is SessionStatus.CANCELLED
        assert session.close()
        _assert_session_ack(sender)
    finally:
        locked.set()
        creating.set()
        thread.join(timeout=5)


def _receive_session(
    watchdog: RetirementWatchdog | None = None, *, cancel: bool = True
) -> transfer_mod.RxSession:
    receiver = object.__new__(transfer_mod.Receiver)
    receiver._enforce_physical_ownership = True
    receiver._sessions_lock, receiver._sessions = threading.Lock(), {}
    receiver._pre_cancelled_rids = {}
    receiver._retirement_watchdog = watchdog
    receiver._shutdown = False
    receiver._ownership_admission_lock = threading.Lock()
    receiver._ownership_poisoned = None
    receiver._dealers = {}
    receiver._registrations = {}
    receiver._messenger = Mock()
    receiver._registrar = SimpleNamespace(
        self_rank_info=SimpleNamespace(instance_name="gen", instance_rank=0)
    )
    receiver._get_or_connect_dealer = Mock(return_value=Mock())
    session = transfer_mod.RxSession(
        401,
        _params(),
        receiver,
        timeout_s=1.0,
        retirement_watchdog=watchdog,
        prompt_embeds_digest=None,
    )
    task = session.prepare_receive(Chunk([], [], TokenRange(0, 16), True))
    assert task is not None
    task.expected_transfers = 2
    candidates, published = {0, 1, 2, 3}, set()
    assert session.try_begin_transfer(
        0,
        {"tcp://ctx:1234"},
        writer_candidates=candidates,
        publish=lambda: published.update(candidates),
        published_writers=published,
    )
    if cancel:
        session.cancel_local()
        session.notify_cancel()
    return session


@pytest.mark.parametrize("actual_writer_results", [False, True])
def test_adp_candidate_acks_do_not_replace_selected_writer_or_aux_evidence(
    actual_writer_results: bool,
) -> None:
    session = _receive_session()
    task = session._kv_tasks[0]
    for rank in (0, 1):
        session.process_session_quiesced(rank)
        session.process_session_quiesced(rank)
    assert not task._get_physical_owner().all_writers_reported
    assert not session.resources_drained()
    if actual_writer_results:
        for rank in (2, 3):
            _publish_report_tokens(session)
            session.process_kv_agent_result(
                rank,
                0,
                True,
                transfer_mod.AgentResult.FAILED,
                kv_result_report_token=_KV_RESULT_REPORT_TOKEN,
            )
        assert task._get_physical_owner().all_writers_reported
        assert not session.resources_drained(), "KV completion cannot retire outstanding AUX"
    session.process_session_quiesced(2)
    assert not session.resources_drained()
    session.process_session_quiesced(3)
    session.process_session_quiesced(3)
    assert session.resources_drained()
    assert session.status is SessionStatus.CANCELLED
    assert not session.is_completed()
    assert session.close()


def test_session_ack_cannot_bypass_existing_unsettled_access() -> None:
    owner = transfer_mod._ReceiveOperationOwner()
    owner.begin_publication()
    owner.seal_writer_cohort(1, published_writers={7, 8})
    owner.finish_publication()
    owner.record_writer_in_doubt(7)
    owner.record_session_quiesced(7)
    owner.record_session_quiesced(8)
    assert not owner.resources_drained
    owner.record_writer_settlement(7)
    assert owner.resources_drained


def test_partial_publication_ignores_ack_from_known_unpublished_candidate() -> None:
    owner = transfer_mod._ReceiveOperationOwner()
    owner.begin_publication()
    owner.seal_writer_cohort(1, published_writers={7, 8})
    owner.abort_publication({7})
    owner.record_session_quiesced(8)
    assert not owner.resources_drained
    owner.record_session_quiesced(7)
    assert owner.resources_drained


def test_stale_or_unsolicited_ack_cannot_settle_an_active_receive() -> None:
    session = _receive_session(cancel=False)
    for rid in (400, 401):
        for rank in (0, 1, 2, 3):
            session._receiver._process_session_quiesced(
                [
                    transfer_mod.MessageType.SESSION_QUIESCED,
                    str(rank).encode("ascii"),
                    str(rid).encode("ascii"),
                ]
            )
    assert session.status is SessionStatus.TRANSFERRING
    assert not session.resources_drained()
    assert not session.close()


def test_foreign_session_ack_is_not_retirement_evidence() -> None:
    session = _receive_session()
    with pytest.raises(RuntimeError):
        session.process_session_quiesced(4)
    for rank in (0, 1, 2, 3):
        session.process_session_quiesced(rank)
    assert not session.resources_drained()
    assert session._receiver._ownership_poisoned is not None


def test_missing_candidate_still_expires_and_late_ack_cannot_reverse_fatal() -> None:
    now, contain = [10.0], Mock()
    watchdog = RetirementWatchdog(contain, clock=lambda: now[0])
    session = _receive_session(watchdog)
    for rank in (0, 1, 2):
        session.process_session_quiesced(rank)
    now[0] = 10.5
    session.process_session_quiesced(2)
    watchdog.progress()
    contain.assert_not_called()
    now[0] = 11.0
    watchdog.progress()
    fatal = watchdog.fatal
    assert fatal is not None and fatal.deadline == 11.0
    session.process_session_quiesced(3)
    watchdog.progress()
    contain.assert_called_once_with(fatal)
    assert watchdog.fatal is fatal
    assert not session.resources_drained()
    assert not session.close()


def _gen_transceiver(session: transfer_mod.RxSession) -> KvCacheTransceiverV2:
    """A single-rank generation transceiver that tracks one receive, rid 401."""
    transceiver = object.__new__(KvCacheTransceiverV2)
    transceiver._init_receive_cancellation_state()
    transceiver._ever_had_recv_session = True
    transceiver._gen_need_sync = False
    transceiver._init_gen_idle_poll(False)
    transceiver._mapping = SimpleNamespace(enable_attention_dp=False, world_size=1, pp_size=1)
    transceiver._recv_sessions, transceiver._recv_reqs = {401: session}, {401: Mock()}
    transceiver._gen_allgather = Mock()
    transceiver._dist = SimpleNamespace(rank=0)
    return transceiver


@pytest.mark.parametrize("terminal", ["cancellation", "timeout"])
def test_nonblocking_gen_progress_notifies_unsettled_senders_once(terminal: str) -> None:
    now = [10.0]
    watchdog = RetirementWatchdog(Mock(), clock=lambda: now[0])
    session = _receive_session(watchdog, cancel=False)
    if terminal == "cancellation":
        session.cancel_local()
    else:
        now[0] = 11.0
    transceiver = _gen_transceiver(session)
    for _ in range(2):
        assert transceiver.check_gen_transfer_status(0) == ([], [], [])
    session._receiver._get_or_connect_dealer.return_value.try_send.assert_called_once_with(
        _cancel(routing=True), wait_for_lock=True
    )
    assert transceiver._recv_sessions == {401: session}
    assert not session.resources_drained()
    for rank in (0, 1, 2, 3):
        session._receiver._process_session_quiesced(
            [transfer_mod.MessageType.SESSION_QUIESCED, str(rank).encode("ascii"), b"401"]
        )
    assert session.resources_drained()
    assert session.close()
    watchdog.stop()


@pytest.mark.parametrize("progress", ["async", "sync"])
@pytest.mark.parametrize("delivery", ["all", "backpressured", "no_bounce"])
@pytest.mark.parametrize("trigger", ["schedule", "digest"])
def test_refused_adp_bounce_receive_cancels_the_unselected_group(
    trigger: str, delivery: str, progress: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two context attention-DP groups, legacy bounce: the selected group refuses."""
    gen_digest, ctx_digest = (b"b" * 32, b"a" * 32) if trigger == "digest" else (None, None)
    bounce = delivery != "no_bounce"
    endpoints = {0: "tcp://ctx0:1234", 1: "tcp://ctx1:1234"}
    full = {endpoints[1]} if delivery == "backpressured" else set()
    cancels = []

    def send_cancel_to_senders(_rid: int, targets: set[str], *, nonblocking: bool) -> set[str]:
        assert nonblocking
        cancels.append(set(targets) - full)
        return cancels[-1]

    receiver = _legacy_receiver(bounce=bounce, send_cancel_to_senders=send_cancel_to_senders)
    session = transfer_mod.RxSession(401, _params(), receiver, prompt_embeds_digest=gen_digest)
    session.receive(_piece())
    task = session._kv_tasks[0]
    # Without bounce, rank 1 stands for a silent writer of the selected group.
    task.expected_transfers = 1 if bounce else 2
    task._writer_routes = list(endpoints.values())
    task._kv_result_report_tokens = dict.fromkeys(endpoints, _KV_RESULT_REPORT_TOKEN)
    assert session.mark_transferring(0)
    session._sender_endpoints.update(endpoints.values())
    senders = {}
    for rank in endpoints:
        senders[rank] = _sender(ownership=False)
        senders[rank]._instance_rank = rank
        senders[rank]._agent = Mock(bounce_enabled=bounce)
    selected = transfer_mod.TxSession(
        401,
        DisaggregatedParams(
            disagg_request_id=401,
            schedule_style=DisaggScheduleStyle.CONTEXT_FIRST
            if trigger == "schedule"
            else DisaggScheduleStyle.GENERATION_FIRST,
        ),
        senders[0],
        prompt_embeds_digest=ctx_digest,
    )
    transceiver = _gen_transceiver(session)

    def deliver(rank: int) -> None:
        _deliver_results(session, rank, _drain(senders[rank]._send_task_queues[0]))

    undelivered = []

    def poll(deliver_cancels: bool = True) -> bool:
        """Poll once, deliver the cancels queued so far, and say whether rid 401 retired."""
        sent_before = len(cancels)
        if progress == "sync":
            retired = transceiver.reap_sync_receives()
        else:
            status = transceiver.check_gen_transfer_status(0)
            retired = status == ([], [401], [])
            assert retired or status == ([], [], [])
        undelivered.extend(cancels[sent_before:])
        while deliver_cancels and undelivered:
            targets = undelivered.pop(0)
            for rank, endpoint in endpoints.items():
                if endpoint in targets:
                    senders[rank]._handle_cancel_session(
                        [transfer_mod.MessageType.CANCEL_SESSION, b"401", b"gen", b"0"]
                    )
                    deliver(rank)
        return retired

    try:
        selected.send(_piece())
        for sender in senders.values():
            sender._respond_with_kv(
                b"gen", _digest_request_data(gen_digest, bounce=bounce, context_first=False)
            )
        deliver(0)
        deliver(1)
        assert session.has_failed() and KvCacheTransceiverV2._retirement_blocked(session)
        if not bounce:
            assert not poll() and not poll()
            assert cancels == []
            return
        start = now = int(transfer_mod.time.monotonic()) + 1.0
        monkeypatch.setattr(transfer_mod.time, "monotonic", lambda: now)
        assert not poll(deliver_cancels=False) and not poll()
        if delivery == "backpressured":
            # One immediate retry, then leave the full socket alone until the backoff ends.
            assert cancels == [{endpoints[0]}, set()]
            now = start + 0.001
            assert not poll() and len(cancels) == 2
            # Poll late for request 401's 2 ms slot. The doubled window puts the next one at 22 ms.
            now = start + 0.007
            assert not poll() and len(cancels) == 3
            full.clear()
            now = start + 0.021
            assert not poll() and len(cancels) == 3
            now = start + 0.022
            assert not poll() and cancels[-1] == {endpoints[1]}
        assert set().union(*cancels) == set(endpoints.values())
        assert poll()
        assert len(cancels) == (4 if delivery == "backpressured" else 1)
        assert transceiver._recv_sessions == {}
    finally:
        selected._closed = True
        session._closed = True
        for sender in senders.values():
            sender._sessions.clear()


@pytest.mark.parametrize("bounce_dst_base", [None, 0x7F0000000000], ids=["none", "region"])
def test_request_data_from_an_older_release_names_the_release_mismatch(bounce_dst_base) -> None:
    with pytest.raises(
        transfer_mod.OlderReleaseRequestError, match="must run the same release"
    ) as error:
        transfer_mod.RecvReqInfo.from_bytes(_older_release_request_info_bytes(bounce_dst_base))
    assert error.value.req_info.unique_rid == 401


def test_request_info_takes_no_report_token_from_the_request_body() -> None:
    current = msgpack.unpackb(_request_info().to_bytes(), raw=False)
    older = msgpack.unpackb(_older_release_request_info_bytes(None), raw=False)
    for fields in (current, older):
        fields["kv_result_report_token"] = b"x" * 64
    assert transfer_mod.RecvReqInfo.from_bytes(msgpack.packb(current)).kv_result_report_token == b""
    with pytest.raises(transfer_mod.OlderReleaseRequestError) as error:
        transfer_mod.RecvReqInfo.from_bytes(msgpack.packb(older))
    assert error.value.req_info.kv_result_report_token == b""


@pytest.mark.parametrize("ownership", [False, True])
def test_request_data_from_an_older_generation_server_fails_it_at_once(
    ownership: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    sender = _sender(ownership=ownership)
    sender._get_or_connect_dealer = Mock()
    # error_once deduplicates against the process-wide key set; start from an empty one.
    monkeypatch.setattr(transfer_mod.logger, "_appeared_keys", set())
    log = Mock()
    monkeypatch.setattr(transfer_mod.logger, "log", log)
    older_request = [
        transfer_mod.MessageType.REQUEST_DATA,
        _older_release_request_info_bytes(None),
    ]

    for _ in range(2):
        sender._respond_with_kv(b"gen", older_request)

    failed = transfer_mod._make_kv_result_msg(
        7,
        401,
        0,
        True,
        transfer_mod.AgentResult.FAILED,
        kv_result_report_token=b"",
    )
    if ownership:
        sent = [sender._send_task_queues[0].get_nowait() for _ in range(2)]
        assert sent == [("tcp://gen:1234", failed)] * 2
        sender._get_or_connect_dealer.assert_not_called()
    else:
        dealer = sender._get_or_connect_dealer.return_value
        assert [call.args for call in dealer.send.call_args_list] == [(failed,)] * 2
    assert sender._get_req_info(401) is None
    errors = [
        call.args[1] for call in log.call_args_list if call.args[0] == transfer_mod.logger.ERROR
    ]
    assert len(errors) == 1
    assert errors[0].startswith("Failing every request from generation server gen rank 0")


def _digest_request_data(
    digest: bytes | None, *, bounce: bool = False, context_first: bool = False
) -> list[bytes]:
    info = _request_info()
    info.prompt_embeds_digest = digest
    info.wants_no_submission_result = bounce
    info.context_first = context_first
    return [transfer_mod.MessageType.REQUEST_DATA, info.to_bytes(), _KV_RESULT_REPORT_TOKEN]


def test_request_info_packs_prompt_embeds_digest_only_when_set() -> None:
    plain = _request_info().to_bytes()
    assert "prompt_embeds_digest" not in msgpack.unpackb(plain, raw=False)
    assert transfer_mod.RecvReqInfo.from_bytes(plain).prompt_embeds_digest is None
    digest = bytes(range(32))
    restored = transfer_mod.RecvReqInfo.from_bytes(_digest_request_data(digest)[1])
    assert restored.prompt_embeds_digest == digest


@pytest.mark.parametrize("style", list(DisaggScheduleStyle))
def test_receiver_sends_prompt_embeds_digest_only_for_generation_first(
    style: DisaggScheduleStyle,
) -> None:
    receiver = object.__new__(transfer_mod.Receiver)
    receiver._registrar = SimpleNamespace(
        self_rank_info=SimpleNamespace(instance_name="gen", instance_rank=0)
    )
    task = transfer_mod.KVRecvTask(
        401,
        _piece(),
        0,
        DisaggregatedParams(disagg_request_id=401, schedule_style=style),
        aux_slot=None,
    )
    task._enforce_physical_ownership = False
    task._prompt_embeds_digest = bytes(32)
    info = receiver._build_recv_req_info(task)
    expected = bytes(32) if style == DisaggScheduleStyle.GENERATION_FIRST else None
    assert info.prompt_embeds_digest == expected


@pytest.mark.parametrize("bounce", [False, True])
@pytest.mark.parametrize("ownership", [False, True])
@pytest.mark.parametrize("request_data_first", [False, True])
@pytest.mark.parametrize(
    ("ctx_digest", "gen_digest", "context_first", "sender_style"),
    [
        (None, None, False, DisaggScheduleStyle.GENERATION_FIRST),
        (b"a" * 32, b"a" * 32, False, DisaggScheduleStyle.GENERATION_FIRST),
        (b"a" * 32, None, False, DisaggScheduleStyle.GENERATION_FIRST),
        (None, b"a" * 32, False, DisaggScheduleStyle.GENERATION_FIRST),
        (b"a" * 32, b"b" * 32, False, DisaggScheduleStyle.GENERATION_FIRST),
        # A generation_first sender refuses a context_first receiver, which
        # never sends a digest, before it compares digests.
        (None, None, True, DisaggScheduleStyle.GENERATION_FIRST),
        (b"a" * 32, None, True, DisaggScheduleStyle.GENERATION_FIRST),
        # A context_first sender owes no auxiliary result, so only a
        # context_first receiver can complete with it.
        (None, None, True, DisaggScheduleStyle.CONTEXT_FIRST),
        (None, None, False, DisaggScheduleStyle.CONTEXT_FIRST),
        # A context_first sender compares no digests.
        (b"a" * 32, None, True, DisaggScheduleStyle.CONTEXT_FIRST),
        # An unset style schedules as context_first.
        (None, None, False, None),
        (None, None, True, None),
    ],
)
def test_sender_refuses_mismatched_publication_before_writing(
    bounce: bool,
    ownership: bool,
    request_data_first: bool,
    ctx_digest: bytes | None,
    gen_digest: bytes | None,
    context_first: bool,
    sender_style: DisaggScheduleStyle | None,
) -> None:
    # Both arrival orders reach the check before any write is dispatched; a
    # mismatch fails the peer's KV and auxiliary results and the TxSession.
    sender = _sender(ownership=ownership)
    dealer = Mock()
    sender._dealers = {"tcp://gen:1234": dealer}
    sender._build_kv_write_meta = Mock(return_value="write")
    sender._enqueue = Mock()
    if request_data_first:
        sender._respond_with_kv(
            b"gen", _digest_request_data(gen_digest, bounce=bounce, context_first=context_first)
        )
    params = DisaggregatedParams(disagg_request_id=401, schedule_style=sender_style)
    session = transfer_mod.TxSession(401, params, sender, prompt_embeds_digest=ctx_digest)
    try:
        session.send(_piece())
        if not request_data_first:
            sender._respond_with_kv(
                b"gen", _digest_request_data(gen_digest, bounce=bounce, context_first=context_first)
            )
        queued = _drain(sender._send_task_queues[0])
        assert all(endpoint == "tcp://gen:1234" for endpoint, _message in queued)
        sent = [message for _endpoint, message in queued]
        # dispatch_task runs on the executor thread, so reports go through the
        # worker queue and never touch the listener's dealers.
        dealer.send.assert_not_called()
        sender_context_first = sender_style != DisaggScheduleStyle.GENERATION_FIRST
        schedule_mismatch = sender_context_first != context_first
        digest_mismatch = not sender_context_first and ctx_digest != gen_digest
        if not schedule_mismatch and not digest_mismatch:
            sender._enqueue.assert_called_once_with("write")
            assert not sent
            assert not session.has_failed()
            if sender_style != DisaggScheduleStyle.GENERATION_FIRST:
                # A matching context_first pair returns before taking any lock.
                locks = sender._sessions_lock, session.lock
                sender._sessions_lock = session.lock = object()
                matching = transfer_mod.RecvReqInfo.from_bytes(
                    _digest_request_data(gen_digest, bounce=bounce, context_first=True)[1]
                )
                assert not sender._refuse_mismatched_publication(session.kv_tasks[0], matching)
                sender._sessions_lock, session.lock = locks
            return
        sender._enqueue.assert_not_called()
        assert sent == [
            transfer_mod._make_kv_result_msg(
                7,
                401,
                0,
                True,
                # A bounce receiver needs to know no write was submitted.
                transfer_mod.AgentResult.NOT_SUBMITTED
                if bounce
                else transfer_mod.AgentResult.FAILED,
                kv_result_report_token=_KV_RESULT_REPORT_TOKEN,
            ),
            transfer_mod._make_aux_result_msg(
                7,
                401,
                transfer_mod.AgentResult.FAILED,
                kv_result_report_token=_KV_RESULT_REPORT_TOKEN,
            ),
        ]
        # The refusal precedes physical admission, so no write waits to drain.
        sender._build_kv_write_meta.assert_not_called()
        assert not session.kv_tasks[0].has_started_physical_operation(0)
        assert session.status is SessionStatus.ERROR
        if schedule_mismatch:
            kind = "schedule_style"
            detail = (
                "context_first context request, generation_first generation request"
                if sender_context_first
                else "generation_first context request, context_first generation request"
            )
        else:
            kind = "prompt_embeds"
            detail = (
                "only the generation request carries prompt_embeds"
                if ctx_digest is None
                else "only the context request carries prompt_embeds"
                if gen_digest is None
                else "the two requests carry different prompt_embeds"
            )
        info = _request_info()
        assert (
            f"{kind} mismatch for disagg_request_id=401: {detail} "
            f"(generation peer {info.instance_name} rank 0)"
        ) in str(session.exception)
        # A bounce publication's peer is settled, so nothing waits on a write to it.
        assert (0 in session._kv_settled_peer_ranks) is bounce
        # The listener still refuses when the executor fails and retires the
        # session between the listener's task snapshot and its dispatch.
        retiring = transfer_mod.TxSession(
            402,
            DisaggregatedParams(disagg_request_id=402, schedule_style=sender_style),
            sender,
            prompt_embeds_digest=ctx_digest,
        )
        retiring.send(_piece())
        dispatch = sender._dispatch_task_to_peer

        def retire_then_dispatch(*args) -> None:
            retiring.set_exception("another generation rank was refused")
            assert retiring.close()
            dispatch(*args)

        sender._dispatch_task_to_peer = retire_then_dispatch
        raced = transfer_mod.RecvReqInfo.from_bytes(
            _digest_request_data(gen_digest, bounce=bounce, context_first=context_first)[1]
        )
        raced.unique_rid = raced.sender_req_id = 402
        sender._respond_with_kv(
            b"gen",
            [transfer_mod.MessageType.REQUEST_DATA, raced.to_bytes(), _KV_RESULT_REPORT_TOKEN],
        )
        del sender._dispatch_task_to_peer
        sender._build_kv_write_meta.assert_not_called()
        raced_results = [
            transfer_mod._make_kv_result_msg(
                7,
                402,
                0,
                True,
                transfer_mod.AgentResult.NOT_SUBMITTED
                if bounce
                else transfer_mod.AgentResult.FAILED,
                kv_result_report_token=_KV_RESULT_REPORT_TOKEN,
            ),
            transfer_mod._make_aux_result_msg(
                7,
                402,
                transfer_mod.AgentResult.FAILED,
                kv_result_report_token=_KV_RESULT_REPORT_TOKEN,
            ),
        ]
        if retiring._need_aux:
            # Failing a session that owes an auxiliary result reports it first.
            raced_results.reverse()
        if bounce and not ownership:
            # close() settled the idle bounce peer before the refusal, which
            # reports its KV result again.
            kv_index = 1 if retiring._need_aux else 0
            raced_results.insert(kv_index, raced_results[kv_index])
        raced_sent = [message for _endpoint, message in _drain(sender._send_task_queues[0])]
        assert raced_sent == raced_results
        if not ownership:
            _assert_legacy_receive_retires(raced_sent, bounce=bounce, context_first=context_first)
        retiring._closed = True
        # A later dispatch to the refused peer neither writes nor reports again.
        reports = dealer.send.call_count
        republished = transfer_mod.RecvReqInfo.from_bytes(
            _digest_request_data(gen_digest, bounce=bounce, context_first=context_first)[1]
        )
        # The refusal itself, not the failed session, stops a repeat.
        assert sender._refuse_mismatched_publication(session.kv_tasks[0], republished)
        sender._dispatch_task_to_peer(session.kv_tasks[0], republished)
        with pytest.raises(RuntimeError):
            session.send_aux()
        sender._enqueue.assert_not_called()
        assert sender._send_task_queues[0].empty()
        assert dealer.send.call_count == reports
        late = transfer_mod.RecvReqInfo.from_bytes(
            _digest_request_data(gen_digest, bounce=bounce, context_first=context_first)[1]
        )
        late.instance_rank = 1
        late_token = b"report-token-456"
        late_dealer = Mock()
        sender._dealers["tcp://gen:1235"] = late_dealer
        sender._registrar.get_peer_rank_info.side_effect = lambda name, rank: SimpleNamespace(
            instance_name=name,
            instance_rank=rank,
            dp_rank=0,
            self_endpoint=f"tcp://gen:{1234 + rank}",
        )

        def publish_late() -> list[list[bytes]]:
            calls = late_dealer.send.call_count
            sender._respond_with_kv(
                b"gen", [transfer_mod.MessageType.REQUEST_DATA, late.to_bytes(), late_token]
            )
            late_sent = [call.args[0] for call in late_dealer.send.call_args_list[calls:]]
            queued = _drain(sender._send_task_queues[0])
            assert all(endpoint == "tcp://gen:1235" for endpoint, _message in queued)
            # With ownership, listener reports share the worker's queue; without
            # it, they go straight to the receiver.
            assert not (late_sent if ownership else queued)
            return [message for _endpoint, message in queued] if ownership else late_sent

        # Another receiver rank publishing after the refusal gets the same
        # terminal results under its own token and endpoint, and its auxiliary
        # failure only once.
        late_results = [
            [late_token if frame == _KV_RESULT_REPORT_TOKEN else frame for frame in message]
            for message in sent
        ]
        assert publish_late() == late_results
        assert publish_late() == late_results[:1]
        assert dealer.send.call_count == reports
    finally:
        session._closed = True
        sender._sessions.clear()


def _legacy_receiver(*, bounce: bool, **methods: object) -> SimpleNamespace:
    """A receiver without ownership for a directly built RxSession."""
    return SimpleNamespace(
        _enforce_physical_ownership=False,
        _agent=SimpleNamespace(bounce_enabled=bounce),
        setup_session=lambda _session: None,
        dispatch_task=lambda _task: None,
        clear_session=lambda _rid: None,
        **methods,
    )


def _deliver_results(session: transfer_mod.RxSession, rank: int, queued: list) -> None:
    """Deliver a sender's queued results and quiescence markers as writer ``rank``."""
    for item in queued:
        if not isinstance(item, tuple):
            session.process_session_quiesced(rank)
            continue
        message = item[1]
        if message[0] == transfer_mod.MessageType.KV_AGENT_RESULT:
            _, _, slice_id, is_last, code, size = transfer_mod._KV_RESULT_FRAME.unpack(message[1])
            status = transfer_mod._AGENT_RESULT_BY_CODE[code]
            session.process_kv_agent_result(rank, slice_id, is_last, status, message[2], size)
        else:
            session.process_aux_agent_result(rank, transfer_mod.AgentResult(message[3].decode()))


def _assert_legacy_receive_retires(
    messages: list[list[bytes]], *, bounce: bool, context_first: bool
) -> None:
    """Deliver one writer's terminal results to a receive without ownership and check it retires."""
    style = (
        DisaggScheduleStyle.CONTEXT_FIRST if context_first else DisaggScheduleStyle.GENERATION_FIRST
    )
    session = transfer_mod.RxSession(
        402,
        DisaggregatedParams(disagg_request_id=402, schedule_style=style),
        _legacy_receiver(bounce=bounce),
        prompt_embeds_digest=None,
    )
    session.receive(_piece())
    task = session._kv_tasks[0]
    task.expected_transfers = 1
    task._kv_result_report_tokens = {7: _KV_RESULT_REPORT_TOKEN}
    assert session.mark_transferring(0)
    _deliver_results(session, 7, [(None, message) for message in messages])
    assert session.has_failed()
    assert not KvCacheTransceiverV2._retirement_blocked(session)
    assert session.close()


def _piece() -> Chunk:
    return Chunk(
        block_ids_per_layer_groups=[np.array([1])],
        kind_per_layer_group=[CacheKind.PAGED],
        token_range=TokenRange(0, 4),
        is_last=True,
    )


def _drain(work_queue: "queue.Queue") -> list:
    items = []
    while not work_queue.empty():
        items.append(work_queue.get_nowait())
    return items
