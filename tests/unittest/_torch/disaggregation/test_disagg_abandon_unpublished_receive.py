# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A generation receive that was never published is abandoned: the context peer is told.

Layers, bottom up (each against the real class named, see abandon_harness.py):
  Receiver.abandon_unpublished_receive   which context ranks get the CANCEL_SESSION (the ranks dispatch_task would have
                                         published to), the unknown-peer / ownership-mode no-ops;
  KvCacheTransceiverV2.abandon_unpublished_receive   the guards (recv session exists, bridge mode, no params) and
                                         that it never raises;
  loopback ZMQ, real Sender + TxSession   the notice reaches the context peer's live send session (cancelled by the
                                         peer), or is parked as a pre-cancel when the session does not exist yet, and is
                                         idempotent;
  the real context sweep                 the cancelled session is retired by check_context_transfer_status and its
                                         DFlash staging slot is released (TxSession.close -> release_sent), which is
                                         what the leak lacked.
The notice carries only the request id: nothing is published, so the receive-ready ordering invariant is untouched.
"""

import threading
from types import SimpleNamespace

import pytest
from abandon_harness import (
    INFO_ENDPOINT,
    Peers,
    RecordingDflash,
    fake_registrar,
    make_params,
    wait_until,
)

from tensorrt_llm._torch.disaggregation.base.transfer import SessionStatus
from tensorrt_llm._torch.disaggregation.native.transfer import Receiver, RxSession
from tensorrt_llm._torch.disaggregation.transceiver import KvCacheTransceiverV2

pytestmark = pytest.mark.cpu_only


# ---- Receiver: which context ranks are told --------------------------------------------------------------------------


class _RecordingReceiver(Receiver):
    """A Receiver without sockets: records what send_cancel_to_senders is asked to do."""

    def __init__(self, registrar, peer_infos, ownership=False) -> None:  # noqa: D401 - no super().__init__ (no ZMQ)
        self._registrar = registrar
        self._enforce_physical_ownership = ownership
        self._shutdown = (
            True  # Receiver.__del__ -> shutdown() returns at once: there is nothing to stop
        )
        self._sessions_lock = threading.Lock()
        self._retirement_watchdog = None
        self._sender_ep_instance_map = {INFO_ENDPOINT: peer_infos} if peer_infos is not None else {}
        self.sent = []

    def send_cancel_to_senders(self, unique_rid, sender_endpoints):
        self.sent.append((unique_rid, set(sender_endpoints)))
        return set(sender_endpoints)


def _peer(dp_size=4, ranks=8):
    return SimpleNamespace(dp_size=dp_size, sender_endpoints=[f"ep{i}" for i in range(ranks)])


def test_known_dp_rank_tells_exactly_the_overlap_ranks_dispatch_task_would_publish_to() -> None:
    seen = []

    def overlap(peer, dp):
        seen.append(dp)
        return SimpleNamespace(ranks=[2 * dp, 2 * dp + 1])  # a TP-2 ctx group per DP rank

    r = _RecordingReceiver(fake_registrar(overlap), _peer())
    assert r.abandon_unpublished_receive(make_params(77, ctx_dp_rank=3), 77) == {"ep6", "ep7"}
    assert r.sent == [(77, {"ep6", "ep7"})] and seen == [3]


def test_generation_first_adp_broadcast_tells_every_dp_group() -> None:
    r = _RecordingReceiver(
        fake_registrar(lambda peer, dp: SimpleNamespace(ranks=[dp])), _peer(dp_size=4, ranks=4)
    )
    assert r.abandon_unpublished_receive(make_params(5, ctx_dp_rank=None), 5) == {
        "ep0",
        "ep1",
        "ep2",
        "ep3",
    }


def test_unknown_peer_is_not_contacted_and_never_blocks() -> None:
    """Only a context server this receiver already knows is addressed: no instance-info round trip on the executor
    thread."""
    r = _RecordingReceiver(fake_registrar(), None)
    assert r.abandon_unpublished_receive(make_params(5), 5) == set() and r.sent == []


def test_ownership_enforced_mode_sends_nothing() -> None:
    r = _RecordingReceiver(fake_registrar(), _peer(), ownership=True)
    assert r.abandon_unpublished_receive(make_params(5), 5) == set() and r.sent == []


# ---- KvCacheTransceiverV2: the guards --------------------------------------------------------------------------------


def _v2(worker, *, bridge=False, recv_sessions=None):
    tc = object.__new__(KvCacheTransceiverV2)
    tc._fp4_mla_bridge_enabled = bridge
    tc._recv_sessions = recv_sessions or {}
    tc._transfer_worker = worker
    return tc


def _req(rid, params):
    return SimpleNamespace(py_request_id=rid, request_id=rid, py_disaggregated_params=params)


def test_transceiver_hands_the_request_id_and_params_to_the_worker() -> None:
    calls = []
    worker = SimpleNamespace(
        abandon_unpublished_receive=lambda params, rid: calls.append((params, rid)) or {"ep"}
    )
    params = make_params(901)
    assert _v2(worker).abandon_unpublished_receive(_req(1, params)) is True
    assert calls == [(params, 901)]  # the unique rid is disagg_request_id, not the local request id


@pytest.mark.parametrize("reply, expected", [(set(), False), ({"ep"}, True)])
def test_transceiver_reports_whether_a_cancel_was_sent(reply, expected) -> None:
    worker = SimpleNamespace(abandon_unpublished_receive=lambda params, rid: reply)
    assert _v2(worker).abandon_unpublished_receive(_req(1, make_params(9))) is expected


def test_transceiver_leaves_a_request_with_a_recv_session_to_cancel_request() -> None:
    worker = SimpleNamespace(
        abandon_unpublished_receive=lambda params, rid: pytest.fail("must not be called")
    )
    tc = _v2(worker, recv_sessions={9: object()})
    assert tc.abandon_unpublished_receive(_req(1, make_params(9))) is False


def test_transceiver_bridge_mode_and_missing_params_are_no_ops() -> None:
    worker = SimpleNamespace(
        abandon_unpublished_receive=lambda params, rid: pytest.fail("must not be called")
    )
    assert _v2(worker, bridge=True).abandon_unpublished_receive(_req(1, make_params(9))) is False
    assert _v2(worker).abandon_unpublished_receive(_req(1, None)) is False


def test_transceiver_never_raises(monkeypatch) -> None:
    warned = []
    monkeypatch.setattr(
        "tensorrt_llm._torch.disaggregation.transceiver.logger.warning",
        lambda msg, *a, **k: warned.append(msg),
    )

    def boom(params, rid):
        raise ValueError("ctx_info_endpoint is required")

    assert (
        _v2(SimpleNamespace(abandon_unpublished_receive=boom)).abandon_unpublished_receive(
            _req(1, make_params(9))
        )
        is False
    )
    assert any("could not notify the context peer" in m for m in warned)


# ---- the wire: a real context peer -----------------------------------------------------------------------------------


@pytest.fixture
def peers(monkeypatch):
    dflash = RecordingDflash()
    p = Peers(monkeypatch, dflash=dflash)
    yield p
    p.shutdown()


def test_notice_cancels_the_live_send_session_and_the_sweep_releases_session_and_staging_slot(
    peers,
) -> None:
    """The leak, closed: before, nothing reached the context peer, so this session and its slot stayed until the
    timeout."""
    session = peers.ctx_session(777)
    assert session.status != SessionStatus.CANCELLED and not session.has_failed()
    # nothing happens on the context side without a notice: the session just waits for the generation peer
    status = peers.sweep_ctx()
    assert 777 in peers.ctx._send_sessions and peers.dflash.released == []
    assert status.completed_request_ids == [] and status.error_request_ids == []

    sent = peers.gen.abandon_unpublished_receive(
        SimpleNamespace(py_request_id=1, request_id=1, py_disaggregated_params=make_params(777))
    )
    assert sent is True

    assert wait_until(lambda: session.status == SessionStatus.CANCELLED)
    assert (
        session.cancelled_by_peer is True
    )  # the peer asked: the same mark a started receive's cancel leaves
    assert peers.dflash.released == []  # the slot is held until the session retires

    peers.sweep_ctx()  # the context loop's next reap: retire cancelled sessions
    assert 777 not in peers.ctx._send_sessions and 777 not in peers.ctx._send_reqs
    assert peers.dflash.released == [
        777
    ]  # TxSession.close -> DFlash release_sent: the staging slot is free again
    assert peers.ctx_reqs[777].py_kv_send_session_retired is True
    assert 777 not in peers.sender._sessions  # unregistered from the Sender


def test_notice_is_idempotent_on_the_peer(peers) -> None:
    session = peers.ctx_session(5)
    req = SimpleNamespace(py_request_id=1, request_id=1, py_disaggregated_params=make_params(5))
    assert peers.gen.abandon_unpublished_receive(req) and peers.gen.abandon_unpublished_receive(req)
    assert wait_until(lambda: session.status == SessionStatus.CANCELLED)
    peers.sweep_ctx()
    peers.sweep_ctx()
    assert peers.dflash.released == [5]  # one release, however many notices


def test_notice_before_the_context_session_exists_is_a_pre_cancel(peers) -> None:
    """The context worker may still be prefilling when the generation request ends: the id is parked and the session,
    created later by respond_and_send_async, is born cancelled."""
    req = SimpleNamespace(py_request_id=1, request_id=1, py_disaggregated_params=make_params(31))
    assert peers.gen.abandon_unpublished_receive(req) is True
    assert wait_until(lambda: 31 in peers.sender._pre_cancelled_rids)

    session = peers.ctx_session(31)  # created after the notice

    assert session.status == SessionStatus.CANCELLED and session.cancelled_by_peer is True
    assert 31 not in peers.sender._pre_cancelled_rids  # consumed by the session
    peers.sweep_ctx()
    assert peers.dflash.released == [31] and 31 not in peers.ctx._send_sessions


def test_notice_for_one_request_leaves_the_other_sessions_alone(peers) -> None:
    keep, gone = peers.ctx_session(10), peers.ctx_session(11)
    req = SimpleNamespace(py_request_id=1, request_id=1, py_disaggregated_params=make_params(11))
    assert peers.gen.abandon_unpublished_receive(req)
    assert wait_until(lambda: gone.status == SessionStatus.CANCELLED)
    peers.sweep_ctx()
    assert peers.dflash.released == [11] and 10 in peers.ctx._send_sessions
    assert keep.status != SessionStatus.CANCELLED and not keep.has_failed()


def test_started_receive_cancel_reaches_the_peer_through_the_endpoints_dispatch_task_records(
    peers,
) -> None:
    """Control (the path that already worked): a STARTED receive's RxSession.cancel notifies the sender endpoints that
    dispatch_task recorded at publication, with the same CANCEL_SESSION the notice sends."""
    session = peers.ctx_session(41)
    rx = RxSession(
        request_id=1,
        params=make_params(41),
        receiver=peers.receiver,
        aux_buffer=None,
        timeout_s=None,
        prompt_len=100,
    )
    rx._sender_endpoints.update(
        {peers.sender.endpoint}
    )  # the effect of Receiver.dispatch_task's publication

    assert rx.cancel() is True

    assert (
        wait_until(lambda: session.status == SessionStatus.CANCELLED) and session.cancelled_by_peer
    )
    peers.sweep_ctx()
    assert peers.dflash.released == [41]


def test_root_cause_a_receive_that_never_published_has_nobody_to_notify(peers) -> None:
    """Why the base code leaks: RxSession.cancel notifies only the endpoints recorded at publication. A request whose
    receive still waited on its admission fence (defer_unready_gen_receives) never published, so even a recv
    session cancelled for it would tell nobody (and the base creates no session at all: cancel_request finds neither a
    send nor a recv session)."""
    session = peers.ctx_session(42)
    rx = RxSession(
        request_id=1,
        params=make_params(42),
        receiver=peers.receiver,
        aux_buffer=None,
        timeout_s=None,
        prompt_len=100,
    )
    assert rx._sender_endpoints == set()

    rx.cancel()

    assert not wait_until(
        lambda: session.status == SessionStatus.CANCELLED, timeout_s=0.5
    )  # nothing arrived
    peers.sweep_ctx()
    assert (
        42 in peers.ctx._send_sessions and peers.dflash.released == []
    )  # session and staging slot stay


def test_context_executor_claim_of_a_peer_cancelled_send_is_not_reported_by_the_status_sweep(
    peers,
) -> None:
    """PRE-EXISTING behaviour of check_context_transfer_status, unchanged here and identical with the flag off: a send
    session cancelled by the peer is retired (session, staging slot) but reported in neither completed nor failed, so
    the executor's AsyncTransferManager claim on the context request (its KV pages) is released only by the transfer
    timeout (reap_context_sends: timed-out -> request_cancellation -> release_transfer). Pinned so a later fix flips it
    knowingly."""
    peers.ctx_session(51)
    assert peers.gen.abandon_unpublished_receive(
        SimpleNamespace(py_request_id=1, request_id=1, py_disaggregated_params=make_params(51))
    )
    assert wait_until(lambda: peers.tx[51].status == SessionStatus.CANCELLED)
    status = peers.sweep_ctx()
    assert peers.dflash.released == [51]
    assert 51 not in status.completed_request_ids and 51 not in status.error_request_ids
