# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The native KV sender's per-slice deadline (RuntimeHooks.kv_send_slice_deadline_s).

Off unless a model sets it; a KV slice or AUX write still in flight past it is parked with its in-flight reservation
held, settles through the normal delivery once it ends, and releases the items of its stream queued behind it in
order.
Device-free: the Sender is built without its constructor and given only the state the code under test reads.
"""

import queue
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tensorrt_llm._torch.disaggregation.native import transfer

pytestmark = pytest.mark.cpu_only


class _Status:
    """A transfer status that stays in progress until `finish` is called."""

    def __init__(self, finish_ok: bool = True) -> None:
        self.in_progress = True
        self._ok = finish_ok
        self._done = False

    def finish(self) -> None:
        self._done = True

    def wait(self, timeout_ms=None) -> bool:
        self.in_progress = not self._done
        return self._done and self._ok

    def last_status_str(self) -> str:
        return "failed"


def _sender(deadline_ms):
    sender = object.__new__(transfer.Sender)
    sender._slice_deadline_ms = deadline_ms
    sender._thread_local = threading.local()
    sender._thread_local.worker_idx = 0
    sender._parked_sends = [[]]
    sender._parked_blocked = [{}]
    sender._pending_settlements = [{}]
    sender._agent = SimpleNamespace(bounce_enabled=False)
    return sender


def _task():
    return SimpleNamespace(lock=threading.Lock(), _native_inflight=1)


def _record(status, rid=5, peer=1, slice_id=0):
    expired = transfer._TransferDeadlineExpired(status, transfer.TransferOp.WRITE, 0.0)
    expired.cleanup = Mock()
    write_meta = SimpleNamespace(unique_rid=rid, peer_rank=peer, slice_id=slice_id, task=Mock())
    return transfer._ParkedKvSend(
        write_meta=write_meta,
        session=Mock(),
        task=_task(),
        timer=None,
        request=None,
        owned=False,
        requires_drain=False,
        settles_unsubmitted=False,
        submitted=[True],
        expired=expired,
    )


def test_a_parked_slice_settles_once_it_ends_and_releases_its_stream_in_order():
    sender = _sender(30_000)
    settled, dispatched = [], []
    sender._settle_kv_submission = lambda *args: settled.append(args[-1])
    sender._dispatch_write_meta = dispatched.append
    status = _Status()
    rec = _record(status)
    sender._park_send(rec)
    queued = [SimpleNamespace(name="next0"), SimpleNamespace(name="next1")]
    sender._parked_blocked[0][(5, 1)].extend(queued)

    sender._poll_parked_sends(0)
    assert settled == [] and dispatched == [] and rec.task._native_inflight == 1
    # The peer lease stays held while the write is in progress.
    rec.expired.cleanup.close.assert_not_called()

    status.finish()
    sender._poll_parked_sends(0)
    assert settled == [(True, None)]
    assert rec.task._native_inflight == 0
    rec.expired.cleanup.close.assert_called_once()
    assert dispatched == queued
    assert sender._parked_sends[0] == [] and sender._parked_blocked[0] == {}


def test_a_parked_slice_that_fails_settles_as_a_failure():
    sender = _sender(30_000)
    settled = []
    sender._settle_kv_submission = lambda *args: settled.append(args[-1])
    status = _Status(finish_ok=False)
    rec = _record(status)
    sender._park_send(rec)
    status.finish()

    sender._poll_parked_sends(0)

    assert settled == [(False, "failed")]
    assert rec.task._native_inflight == 0


class _RecordingStatus(_Status):
    """A status that records the timeout of each wait."""

    def __init__(self) -> None:
        super().__init__()
        self.timeouts = []

    def wait(self, timeout_ms=None) -> bool:
        self.timeouts.append(timeout_ms)
        return super().wait(timeout_ms)


def _submitting_sender(status):
    sender = _sender(30_000)
    sender._agent = SimpleNamespace(
        bounce_enabled=False,
        check_remote_descs=lambda remote_name, dst_descs: True,
        submit_transfer_requests=lambda request: status,
    )
    return sender


def _write_request():
    return SimpleNamespace(op=transfer.TransferOp.WRITE, remote_name="peer", dst_descs=None)


def _unowned_task():
    return SimpleNamespace(
        lock=threading.Lock(), _native_inflight=0, _enforce_physical_ownership=False
    )


def test_a_kv_slice_past_the_deadline_is_parked_at_submission():
    status = _RecordingStatus()
    sender = _submitting_sender(status)
    task = _unowned_task()

    with pytest.raises(transfer._TransferDeadlineExpired) as raised:
        sender._submit_transfer(task, 1, _write_request(), may_park=True)

    assert status.timeouts == [30_000]
    assert raised.value.status is status and raised.value.cleanup is not None
    # The in-flight reservation is held until the parked slice settles.
    assert task._native_inflight == 1


def test_a_slice_that_may_not_park_waits_without_the_deadline():
    """A caller that does not opt in (the fabric retry) keeps the stock wait and result."""
    status = _RecordingStatus()
    sender = _submitting_sender(status)
    task = _unowned_task()

    assert sender._submit_transfer(task, 1, _write_request()) == (False, "failed")
    assert status.timeouts == [None]
    assert task._native_inflight == 0


def test_released_slices_stop_when_their_stream_parks_again_or_the_worker_is_full(monkeypatch):
    monkeypatch.setattr(transfer, "_SEND_PARK_MAX", 1)
    sender = _sender(30_000)
    sender._settle_kv_submission = lambda *args: None
    dispatched = []

    def dispatch(write_meta):
        dispatched.append(write_meta)
        # This slice parks too, on its own stream.
        sender._park_send(_record(_Status(), rid=write_meta.unique_rid))

    sender._dispatch_write_meta = dispatch
    status = _Status()
    sender._park_send(_record(status, rid=5))
    first, second = (SimpleNamespace(unique_rid=5, peer_rank=1) for _ in range(2))
    other = SimpleNamespace(unique_rid=6, peer_rank=1)
    sender._parked_blocked[0][(5, 1)].extend([first, second])
    sender._parked_blocked[0][(6, 1)] = [other]

    status.finish()
    sender._poll_parked_sends(0)

    assert dispatched == [first]
    assert sender._parked_blocked[0] == {(5, 1): [second], (6, 1): [other]}


def test_held_slices_wait_for_an_unsent_in_doubt_report():
    sender = _sender(30_000)
    sender._settle_kv_submission = lambda *args: None
    dispatched = []
    sender._dispatch_write_meta = dispatched.append
    status = _Status()
    sender._park_send(_record(status))
    queued = SimpleNamespace(name="next")
    sender._parked_blocked[0][(5, 1)].append(queued)
    pending = SimpleNamespace(initial_report=object())
    sender._pending_settlements[0][("task", 0)] = pending

    status.finish()
    sender._poll_parked_sends(0)
    assert dispatched == [] and sender._parked_sends[0] == []

    pending.initial_report = None
    sender._poll_parked_sends(0)
    assert dispatched == [queued] and sender._parked_blocked[0] == {}


@pytest.mark.timeout(60)
def test_the_worker_settles_its_parked_slices_before_it_stops(monkeypatch):
    monkeypatch.setattr(transfer.torch.cuda, "set_device", Mock())
    monkeypatch.setattr(transfer, "CUASSERT", Mock())
    monkeypatch.setattr(transfer, "cudart", SimpleNamespace(cudaSetDevice=Mock(return_value=0)))
    sender = _sender(30_000)
    sender._device_id = 0
    sender._send_task_queues = [queue.Queue()]
    settled = []
    sender._settle_kv_submission = lambda *args: settled.append(args[-1])
    status = _Status()
    sender._park_send(_record(status))
    polls = []

    def poll(timeout_ms=None):
        polls.append(timeout_ms)
        if len(polls) == 3:
            status.finish()
        return _Status.wait(status, timeout_ms)

    status.wait = poll
    sender._send_task_queues[0].put(None)

    sender._process_task_queue(0)

    assert settled == [(True, None)]
    assert sender._parked_sends[0] == [] and sender._parked_blocked[0] == {}


def _worker_sender(monkeypatch):
    monkeypatch.setattr(transfer.torch.cuda, "set_device", Mock())
    monkeypatch.setattr(transfer, "CUASSERT", Mock())
    monkeypatch.setattr(transfer, "cudart", SimpleNamespace(cudaSetDevice=Mock(return_value=0)))
    sender = _sender(30_000)
    sender._device_id = 0
    sender._send_task_queues = [queue.Queue()]
    return sender


def _held_behind_a_report(sender, reports_before_sent: int):
    """Hold a slice behind an IN_DOUBT report that goes out on the given in-doubt poll, with nothing parked."""
    queued = SimpleNamespace(name="next")
    sender._parked_blocked[0][(5, 1)] = [queued]
    sender._pending_settlements[0][("task", 0)] = SimpleNamespace(initial_report=object())
    polls = []

    def poll_in_doubt(thread_idx):
        polls.append(thread_idx)
        if len(polls) == reports_before_sent:
            sender._pending_settlements[0].clear()

    sender._poll_in_doubt_transfers = poll_in_doubt
    return queued


@pytest.mark.timeout(60)
def test_a_held_slice_goes_out_once_the_report_is_sent_without_another_queue_item(monkeypatch):
    sender = _worker_sender(monkeypatch)
    queued = _held_behind_a_report(sender, reports_before_sent=1)
    dispatched = []

    def dispatch(write_meta):
        dispatched.append(write_meta)
        sender._send_task_queues[0].put(None)

    sender._dispatch_write_meta = dispatch

    sender._process_task_queue(0)

    assert dispatched == [queued] and sender._parked_blocked[0] == {}


@pytest.mark.timeout(60)
def test_a_stopping_worker_delivers_its_held_slices_and_exits(monkeypatch):
    sender = _worker_sender(monkeypatch)
    queued = _held_behind_a_report(sender, reports_before_sent=2)
    dispatched = []
    sender._dispatch_write_meta = dispatched.append
    sender._send_task_queues[0].put(None)

    sender._process_task_queue(0)

    assert dispatched == [queued] and sender._parked_blocked[0] == {}


@pytest.mark.timeout(60)
def test_a_rejection_of_a_parked_stream_waits_behind_the_parked_write(monkeypatch):
    sender = _worker_sender(monkeypatch)
    sender._num_threads = 1
    sent = []
    sender._get_or_connect_thread_dealer = lambda endpoint: SimpleNamespace(
        send=lambda message: sent.append((endpoint, message))
    )
    sender._settle_kv_submission = lambda *args: None
    status = _Status()
    sender._park_send(_record(status))
    # One rejection of the parked stream (5, 1) and one of another stream.
    info = SimpleNamespace(unique_rid=5, instance_rank=1)
    sender._route_result_messages_to_receiver(info, "gen", [["FAILED"]], defer_to_worker=True)
    other = SimpleNamespace(unique_rid=6, instance_rank=1)
    sender._route_result_messages_to_receiver(other, "gen", [["OTHER"]], defer_to_worker=True)
    polls = []

    def poll(timeout_ms=None):
        polls.append(timeout_ms)
        if len(polls) == 3:
            assert sent == [("gen", ["OTHER"])]
            status.finish()
        return _Status.wait(status, timeout_ms)

    status.wait = poll
    sender._send_task_queues[0].put(None)

    sender._process_task_queue(0)

    assert sent == [("gen", ["OTHER"]), ("gen", ["FAILED"])]
    assert sender._parked_sends[0] == [] and sender._parked_blocked[0] == {}


def test_a_rejection_without_a_deadline_keeps_its_two_field_record():
    sender = _sender(None)
    sender._num_threads = 1
    sender._send_task_queues = [queue.Queue()]
    info = SimpleNamespace(unique_rid=5, instance_rank=1)

    sender._route_result_messages_to_receiver(info, "gen", [["FAILED"]], defer_to_worker=True)

    assert sender._send_task_queues[0].get_nowait() == ("gen", ["FAILED"])


def _quiescing_sender(deadline_ms, sender=None):
    sender = _sender(deadline_ms) if sender is None else sender
    sender._num_threads = 1
    sender._sessions_lock = threading.Lock()
    sender._pre_cancelled_rids = {5}
    sender._get_session = lambda rid: None
    sender._pending_session_quiescence = {}
    sender._instance_rank = 0
    sent = []
    sender._get_or_connect_thread_dealer = lambda endpoint: SimpleNamespace(send=sent.append)
    return sender, sent


def test_a_session_quiesced_ack_waits_for_a_parked_write_of_its_stream():
    sender, sent = _quiescing_sender(30_000)
    status = _Status()
    sender._park_send(_record(status))
    marker = transfer._SessionQuiescence(5, 1, "gen")

    assert not sender._send_session_quiesced(marker)
    assert sent == []

    sender._settle_kv_submission = lambda *args: None
    status.finish()
    sender._poll_parked_sends(0)
    assert sender._send_session_quiesced(marker)
    assert len(sent) == 1 and sent[0][0] == transfer.MessageType.SESSION_QUIESCED


def test_a_session_quiesced_ack_ignores_other_streams_and_senders_without_a_deadline():
    sender, sent = _quiescing_sender(30_000)
    sender._park_send(_record(_Status(), rid=6))
    assert sender._send_session_quiesced(transfer._SessionQuiescence(5, 1, "gen"))

    stock, stock_sent = _quiescing_sender(None)
    assert stock._send_session_quiesced(transfer._SessionQuiescence(5, 1, "gen"))
    assert len(sent) == len(stock_sent) == 1


@pytest.mark.timeout(60)
def test_a_stopping_worker_sends_a_session_ack_held_behind_a_parked_write(monkeypatch):
    sender, sent = _quiescing_sender(30_000, _worker_sender(monkeypatch))
    sender._settle_kv_submission = lambda *args: sent.append("slice result")
    status = _Status()
    sender._park_send(_record(status))
    # A cancel acknowledgment of the parked stream, then shutdown's stop sentinel.
    sender._send_task_queues[0].put(transfer._SessionQuiescence(5, 1, "gen"))
    sender._send_task_queues[0].put(None)
    polls = []

    def poll(timeout_ms=None):
        polls.append(timeout_ms)
        if len(polls) == 3:
            assert sent == []
            status.finish()
        return _Status.wait(status, timeout_ms)

    status.wait = poll

    sender._process_task_queue(0)

    assert [message if message == "slice result" else message[0] for message in sent] == [
        "slice result",
        transfer.MessageType.SESSION_QUIESCED,
    ]
    assert sender._parked_sends[0] == [] and sender._parked_blocked[0] == {}
    assert sender._send_task_queues[0].empty()


@pytest.mark.parametrize(
    "deadline_ms, recover_agent, agent, unparkable",
    [
        (30_000, None, SimpleNamespace(bounce_enabled=False), False),
        (30_000, Mock(), SimpleNamespace(bounce_enabled=False), True),
        (30_000, None, SimpleNamespace(), True),
    ],
    ids=["parkable", "agent_recovery", "status_without_in_progress"],
)
def test_the_setup_diagnostic_names_a_deadline_no_write_can_use(
    deadline_ms, recover_agent, agent, unparkable
):
    sender = _sender(deadline_ms)
    sender._recover_agent = recover_agent

    reason = transfer._send_deadline_unparkable_reason(sender, agent)

    assert (reason is not None) is unparkable


class _StepStatus(_Status):
    """A status that records each wait's timeout and finishes on its `finish_on`-th wait."""

    def __init__(self, finish_on: int) -> None:
        super().__init__()
        self.timeouts = []
        self._finish_on = finish_on

    def wait(self, timeout_ms=None) -> bool:
        self.timeouts.append(timeout_ms)
        if len(self.timeouts) == self._finish_on:
            self.finish()
        return super().wait(timeout_ms)


def test_an_unparked_write_settles_the_finished_parked_slices_while_it_waits():
    status = _StepStatus(finish_on=2)
    sender = _submitting_sender(status)
    settled, dispatched = [], []
    sender._settle_kv_submission = lambda *args: settled.append(args[-1])
    sender._dispatch_write_meta = dispatched.append
    parked_status = _Status()
    sender._park_send(_record(parked_status))
    held = SimpleNamespace(name="next")
    sender._parked_blocked[0][(5, 1)].append(held)
    parked_status.finish()
    task = _unowned_task()

    assert sender._submit_transfer(task, 1, _write_request()) == (True, None)

    step_ms = max(1, int(transfer._SEND_PARK_POLL_S * 1000))
    # The first step settles the finished parked slice; with nothing parked the write is waited for as stock.
    assert status.timeouts == [step_ms, None]
    assert settled == [(True, None)] and sender._parked_sends[0] == []
    # Slices held behind it wait for the worker's loop.
    assert dispatched == [] and sender._parked_blocked[0] == {(5, 1): [held]}
    assert task._native_inflight == 0


class _TimedStatus:
    """A transfer status that ends `after_s` seconds after it is created; `wait(ms)` blocks for up to `ms`."""

    def __init__(self, after_s: float, ok: bool = True) -> None:
        self._end = time.monotonic() + after_s
        self._ok = ok
        self.in_progress = True

    def wait(self, timeout_ms=None) -> bool:
        left = self._end - time.monotonic()
        if timeout_ms is not None:
            left = min(left, timeout_ms / 1000)
        if left > 0:
            time.sleep(left)
        self.in_progress = time.monotonic() < self._end
        return not self.in_progress and self._ok

    def last_status_str(self) -> str:
        return "failed"


class _RaisingStatus(_Status):
    """A status that raises once its transfer ends."""

    def wait(self, timeout_ms=None) -> bool:
        if self._done:
            raise RuntimeError("status lost")
        return super().wait(timeout_ms)


def _aux_meta(rid):
    aux_task = SimpleNamespace(
        lock=threading.Lock(),
        _native_inflight=0,
        _enforce_physical_ownership=False,
        _perf_timer=None,
        _transfer_count=0,
        is_done=False,
        complete=Mock(),
        fail=Mock(),
    )
    session = SimpleNamespace(
        lock=threading.Lock(),
        aux_task=aux_task,
        _routed_cancelled=False,
        _reported_aux_peer_ranks=set(),
        _direct_aux_started_peer_ranks=set(),
        _claim_aux_terminal_result=lambda peer: True,
        has_failed=lambda: False,
        set_exception=Mock(),
    )
    write_meta = SimpleNamespace(
        unique_rid=rid,
        peer_rank=1,
        slice_id=None,
        task=aux_task,
        meta_type=transfer.WriteMetaType.AUX,
        src_ptrs=SimpleNamespace(size=1),
        agent_generation=None,
        peer_endpoint="gen",
        kv_result_report_token=b"token",
        expected_transfers=1,
    )
    return write_meta, session


def _aux_sender(monkeypatch, sender, statuses):
    """Make `sender` deliver AUX writes; request `rid` writes through `statuses[rid]()`.

    Returns the sessions by request, for the caller to fill, and the result messages sent.
    """
    sessions, sent = {}, []
    monkeypatch.setattr(
        transfer.Sender,
        "_make_agent_request",
        staticmethod(
            lambda write_meta, device_id: SimpleNamespace(
                rid=write_meta.unique_rid, **vars(_write_request())
            )
        ),
    )
    sender._device_id = 0
    sender._instance_rank = 0
    sender._agent = SimpleNamespace(
        bounce_enabled=False,
        check_remote_descs=lambda remote_name, dst_descs: True,
        submit_transfer_requests=lambda request: statuses[request.rid](),
    )
    sender._get_session = lambda rid: sessions.get(rid)
    sender._get_result_dealer = lambda endpoint: SimpleNamespace(send=sent.append)
    return sessions, sent


@pytest.mark.timeout(60)
def test_a_stalled_aux_write_parks_so_an_aux_held_behind_a_parked_slice_goes_out(monkeypatch):
    """An AUX held behind a parked KV slice goes out once the slice ends, not after another AUX's stall.

    Another request's AUX write stalls; it parks past the deadline, so the worker releases this request's held AUX.
    """
    stall_s, deadline_ms = 1.0, 20
    sender = _worker_sender(monkeypatch)
    sender._slice_deadline_ms = deadline_ms
    statuses = {6: lambda: _TimedStatus(stall_s), 5: lambda: _TimedStatus(0.0)}
    sessions, _ = _aux_sender(monkeypatch, sender, statuses)
    own_aux, sessions[5] = _aux_meta(5)
    other_aux, sessions[6] = _aux_meta(6)
    sender._settle_kv_submission = lambda *args: None
    delivered = []
    started = time.monotonic()
    sender._settle_aux_submission = lambda write_meta, *args: delivered.append(
        (write_meta.unique_rid, args[-1], time.monotonic() - started)
    )
    # This request's KV slice is parked and ends shortly; its AUX write is held behind it.
    sender._park_send(_record(_TimedStatus(0.05), rid=5))
    sender._parked_blocked[0][(5, 1)].append(own_aux)
    sender._send_task_queues[0].put(other_aux)
    sender._send_task_queues[0].put(None)

    sender._process_task_queue(0)

    assert [(rid, result) for rid, result, _ in delivered] == [(5, (True, None)), (6, (True, None))]
    assert delivered[0][2] < stall_s / 2 <= stall_s <= delivered[1][2]
    assert own_aux.task._native_inflight == other_aux.task._native_inflight == 0
    assert sender._parked_sends[0] == [] and sender._parked_blocked[0] == {}


def test_without_a_deadline_an_aux_write_waits_as_stock(monkeypatch):
    sender = _sender(None)
    status = _RecordingStatus()
    status.finish()
    sessions, sent = _aux_sender(monkeypatch, sender, {5: lambda: status})
    aux, sessions[5] = _aux_meta(5)

    sender._deliver_aux_to_agent(aux)

    assert status.timeouts == [None]
    assert sender._parked_sends[0] == [] and sender._parked_blocked[0] == {}
    assert [message[2] for message in sent] == [b"5"]
    assert aux.task._native_inflight == 0
    aux.task.complete.assert_called_once()


def test_a_parked_aux_failure_is_reported_for_its_request_only(monkeypatch):
    sender = _sender(30_000)
    statuses = {5: _Status(finish_ok=False), 6: _Status(), 7: _RaisingStatus()}
    sessions, sent = _aux_sender(
        monkeypatch, sender, {rid: (lambda s=s: s) for rid, s in statuses.items()}
    )
    metas = {}
    for rid in statuses:
        metas[rid], sessions[rid] = _aux_meta(rid)
        sender._deliver_aux_to_agent(metas[rid])
    assert len(sender._parked_sends[0]) == 3 and sent == []
    assert all(meta.task._native_inflight == 1 for meta in metas.values())

    for status in statuses.values():
        status.finish()
    sender._poll_parked_sends(0)

    results = {int(message[2]): message[3] for message in sent}
    assert results == {
        5: transfer.AgentResult.FAILED.value.encode("ascii"),
        6: transfer.AgentResult.SUCCESS.value.encode("ascii"),
    }
    sessions[5].set_exception.assert_called_once()
    sessions[6].set_exception.assert_not_called()
    # A status that raises fails only its own write.
    metas[7].task.fail.assert_called_once()
    metas[5].task.fail.assert_not_called() and metas[6].task.fail.assert_not_called()
    assert all(meta.task._native_inflight == 0 for meta in metas.values())
    assert sender._parked_sends[0] == [] and sender._parked_blocked[0] == {}
