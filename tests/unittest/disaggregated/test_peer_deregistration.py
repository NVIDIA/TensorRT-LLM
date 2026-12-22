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
"""DEREGISTER_RANK_INFO: a generation rank that shuts down tells the context ranks that it leaves.

A context rank then takes no new write and no later registration from it, drops its state for it,
fails the live sessions that wait for it, and invalidates its transfer agent entry when the last
write to it ends.
"""

import threading
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from tensorrt_llm._torch.disaggregation.base.transfer import SessionStatus, WaitResult
from tensorrt_llm._torch.disaggregation.native import transfer

pytestmark = pytest.mark.cpu_only

# The registration token that the generation ranks of these tests send with their departure.
_TOKEN = bytes(range(16))


def _deregister(rank: bytes, token: bytes = _TOKEN) -> list[bytes]:
    """The DEREGISTER_RANK_INFO of generation rank ``rank`` of instance "gen"."""
    return [transfer.MessageType.DEREGISTER_RANK_INFO, b"gen", rank, token]


_DEREGISTER_GEN0 = _deregister(b"0")
# Every per-peer cache of the sender, with a value of the type it holds.
_PEER_CACHES = {
    "_remote_agent_descriptors": b"desc",
    "_deferred_remote_agents": (b"desc", 0.0),
    "_peer_load_failures": 1,
    "_peer_rebuild_descriptors": b"desc",
    "_peer_disconnect_failures": 1,
    "_peer_disconnect_heard_seq": 1,
    "_peer_heard_seq": 1,
    "_peer_instance_names": "gen",
}


@pytest.fixture
def cuda_free(monkeypatch):
    monkeypatch.setattr(transfer.torch.cuda, "set_device", Mock())
    monkeypatch.setattr(transfer.cudart, "cudaSetDevice", Mock())
    monkeypatch.setattr(transfer, "CUASSERT", Mock())


@pytest.fixture
def sender(monkeypatch, cuda_free) -> transfer.Sender:
    monkeypatch.setenv("TRTLLM_NIXL_KVCACHE_BACKEND", "UCX")
    monkeypatch.setattr(transfer.NixlTransferAgent, "supports_handle_retirement", True)
    monkeypatch.setattr(transfer.Sender, "_start_listener", Mock())
    monkeypatch.setattr(threading.Thread, "start", Mock())
    monkeypatch.setattr(transfer, "ZMQMessenger", Mock())
    agent = Mock(supports_handle_retirement=True, bounce_enabled=False)
    registrar = Mock(self_rank_info=SimpleNamespace(device_id=0, instance_rank=0))
    sender = transfer.Sender(registrar, agent)
    sender.shutdown = Mock()  # The fixture starts no sockets or worker threads.
    sender._loaded_remote_agents.update({"gen0", "gen1"})
    sender._remote_agent_descriptors.update(gen0=b"desc0", gen1=b"desc1")
    return sender


def _write_to(name: str) -> SimpleNamespace:
    return SimpleNamespace(remote_name=name)


@pytest.mark.parametrize("owned", [False, True], ids=["unowned", "owned"])
def test_departed_peer_is_released_after_its_last_write(sender, owned):
    """Without ownership, the NIXL entry of the peer goes.

    With ownership, an in-doubt handle to the peer can outlive its last write. Thus only the direct
    peer copy mapping goes, and with it the hold on the KV pool of the peer.
    """
    sender._enforce_physical_ownership = owned
    sender._peer_refresh_enabled = not owned
    task = SimpleNamespace(
        _enforce_physical_ownership=owned, retire_unsubmitted_physical_operation=Mock()
    )
    release = (
        sender._agent.direct_peer_copy_retire_mapping
        if owned
        else sender._agent.invalidate_remote_agent
    )

    def submit(*_args):
        for name, value in _PEER_CACHES.items():
            getattr(sender, name).update(gen0=value, gen1=value)
        sender._deregister_peer_rank(_DEREGISTER_GEN0)
        release.assert_not_called()
        # The departed peer takes no new write. Other peers are not affected.
        with pytest.raises(transfer._TransferNotSubmittedError, match="gen0 deregistered"):
            sender._submit_transfer(task, 1, _write_to("gen0"))
        with sender._counted_peer_writes((_write_to("gen1"),)):
            pass
        return True, None

    sender._submit_fallback_transfer = submit
    assert sender._submit_transfer(task, 0, _write_to("gen0")) == (True, None)
    release.assert_called_once_with("gen0")
    # Neither a deferred reload nor agent recovery can load the departed peer again.
    for name in _PEER_CACHES:
        assert set(getattr(sender, name)) == {"gen1"}, name
    sender._registrar.unregister.assert_called_once_with("gen", 0)
    assert not sender._peer_transfer_counts
    # An owned write gives its refused physical operation back unsubmitted.
    retired = task.retire_unsubmitted_physical_operation.call_args_list
    assert retired == ([call(1)] if owned else [])

    # A peer without a write in flight is released at once.
    sender._deregister_peer_rank(_deregister(b"1"))
    assert release.call_args_list == [call("gen0"), call("gen1")]
    assert list(sender._departed_peers) == ["gen0", "gen1"]
    # With ownership, the NIXL entries stay until Sender.shutdown.
    assert sender._loaded_remote_agents == ({"gen0", "gen1"} if owned else set())
    if owned:
        sender._agent.invalidate_remote_agent.assert_not_called()


def _save_request(sender: transfer.Sender, rid: int, name: str, rank: int) -> transfer.RecvReqInfo:
    info = transfer.RecvReqInfo(
        sender_req_id=rid,
        instance_name=name,
        instance_rank=rank,
        block_ids_per_layer_groups=[],
        unique_rid=rid,
    )
    sender._add_req_info(rid, rank, info)
    return info


def _register_gen0_and_gen1(sender: transfer.Sender) -> None:
    """A registrar that drops the RankInfo of a rank when the rank deregisters."""
    rank_infos = {
        ("gen", rank): SimpleNamespace(instance_rank=rank, dp_rank=0, self_endpoint=None)
        for rank in (0, 1)
    }
    sender._registrar.get_peer_rank_info.side_effect = lambda name, rank: rank_infos[(name, rank)]
    sender._registrar.unregister.side_effect = lambda name, rank: rank_infos.pop((name, rank))
    sender._registrar.get_peer_overlap.return_value = SimpleNamespace(ranks=[0, 1])


def test_a_later_send_to_a_departed_rank_fails_its_task_and_reaches_the_other_ranks(sender):
    """The write to the departed rank fails the task. The other rank still gets its write."""
    _register_gen0_and_gen1(sender)
    for rank in (0, 1):
        _save_request(sender, 7, "gen", rank)
    sender._deregister_peer_rank(_DEREGISTER_GEN0)

    def build_aux_write_meta(_task, info):
        # Like the real builder, look up the RankInfo of the peer first.
        sender._registrar.get_peer_rank_info(info.instance_name, info.instance_rank)
        return SimpleNamespace(peer_rank=info.instance_rank)

    sender._build_aux_write_meta = build_aux_write_meta
    sender._enqueue = Mock()
    task = transfer.AuxSendTask(transfer.DisaggregatedParams(disagg_request_id=7), slot=None)

    sender.dispatch_task(task, dict(sender._get_req_info(7)))

    assert task.status == transfer.TaskStatus.ERROR
    assert [enqueued.args[0].peer_rank for enqueued in sender._enqueue.call_args_list] == [1]


# The departed rank is gen0, which never sent its request. The session exists before the departure,
# the request creates the session after it, or the request of gen1 arrives after it.
@pytest.mark.parametrize("order", ["session_first", "session_last", "request_last"])
def test_departure_fails_a_request_that_needs_the_rank_before_the_rank_asks(sender, order):
    """The overlap of the generation instance names each rank that the request needs."""
    _register_gen0_and_gen1(sender)
    params = transfer.DisaggregatedParams(disagg_request_id=7)
    if order != "request_last":
        _save_request(sender, 7, "gen", 1)
        assert not sender.has_all_peer_req_infos(7)
    if order != "session_last":
        session = transfer.TxSession(7, params, sender, prompt_embeds_digest=None)
        assert session.status == SessionStatus.INIT

    sender._deregister_peer_rank(_DEREGISTER_GEN0)

    if order == "session_last":
        # The request can never complete, so it stops its wait, and its session fails.
        assert sender.has_all_peer_req_infos(7)
        session = transfer.TxSession(7, params, sender, prompt_embeds_digest=None)
    elif order == "request_last":
        assert session.status == SessionStatus.INIT
        request = transfer.RecvReqInfo(
            sender_req_id=7,
            instance_name="gen",
            instance_rank=1,
            block_ids_per_layer_groups=[],
            unique_rid=7,
        )
        sender._respond_with_kv(
            b"", [transfer.MessageType.REQUEST_DATA, request.to_bytes(), bytes(16)]
        )
    assert session.status == SessionStatus.ERROR
    assert "generation peer gen0 deregistered" in str(session.exception)


def _register(sender: transfer.Sender, monkeypatch, rank: int, *token: bytes) -> None:
    """Apply a REGISTER_RANK_INFO of generation rank ``rank``. An older build sends no token."""
    rank_info = SimpleNamespace(instance_name="gen", instance_rank=rank, transfer_engine_info=b"")
    monkeypatch.setattr(transfer.RankInfo, "from_bytes", Mock(return_value=rank_info))
    sender._register_peer_rank(b"", [transfer.MessageType.REGISTER_RANK_INFO, b"", *token])


def test_a_departure_needs_the_token_of_the_registration(sender, monkeypatch):
    """A forged departure must not fail the requests of a live rank or refuse its registrations."""
    sender._peer_refresh_enabled = False
    _register(sender, monkeypatch, 0, _TOKEN)
    # A departure without a token is ignored, also for gen1, which did not register here.
    for forged in (_deregister(b"0", b""), _deregister(b"0", bytes(16)), _deregister(b"1", b"")):
        sender._deregister_peer_rank(forged)
    assert not sender._departed_peers
    sender._registrar.unregister.assert_not_called()
    sender._agent.invalidate_remote_agent.assert_not_called()

    sender._deregister_peer_rank(_DEREGISTER_GEN0)
    sender._registrar.unregister.assert_called_once_with("gen", 0)
    sender._agent.invalidate_remote_agent.assert_called_once_with("gen0")
    # A registration with the token of the departure is older than the departure.
    sender._registrar.register.reset_mock()
    _register(sender, monkeypatch, 0, _TOKEN)
    sender._registrar.register.assert_not_called()

    # A departure of a rank that did not register here cannot refuse the registration of the rank.
    sender._deregister_peer_rank(_deregister(b"1", bytes(16)))
    _register(sender, monkeypatch, 1, _TOKEN)
    sender._registrar.register.assert_called_once()
    assert list(sender._departed_peers) == ["gen0"]
    # A rank of an older build registers without a token, so no departure applies to it.
    _register(sender, monkeypatch, 2)
    sender._deregister_peer_rank(_deregister(b"2"))
    assert list(sender._departed_peers) == ["gen0"]


def test_a_deferred_bounce_scatter_keeps_its_departed_peer_loaded(sender):
    """The remote scatter can still use the bounce control registration of the peer."""
    sender._peer_refresh_enabled = True
    sender._agent.bounce_enabled = True
    status = Mock(wait=Mock(return_value=False), is_unquiesced=Mock(return_value=False))
    status.wait_for_bounce_scatter_drain.return_value = False
    sender._agent.submit_transfer_requests.return_value = status
    task = transfer.SendTaskBase(transfer.DisaggregatedParams(disagg_request_id=7))
    write = SimpleNamespace(op=transfer.TransferOp.WRITE, remote_name="gen0", dst_descs=[])

    with pytest.raises(transfer._DestinationDrainUnproven) as undrained:
        sender._submit_transfer(task, 0, write)
    sender._deregister_peer_rank(_DEREGISTER_GEN0)
    sender._agent.invalidate_remote_agent.assert_not_called()
    assert sender._peer_transfer_counts == {"gen0": 1}

    # The settlement closes the lease when it reports, after the scatter drains.
    undrained.value.peer_lease.close()
    sender._agent.invalidate_remote_agent.assert_called_once_with("gen0")
    assert sender._loaded_remote_agents == {"gen1"}
    assert not sender._peer_transfer_counts


def test_a_departure_keeps_a_failed_session_open_until_its_other_write_ends(sender):
    """The departure fails the session, but the write to gen1 can still read the source pages."""
    _register_gen0_and_gen1(sender)
    for rank in (0, 1):
        _save_request(sender, 7, "gen", rank)
    params = transfer.DisaggregatedParams(disagg_request_id=7)
    session = transfer.TxSession(7, params, sender, prompt_embeds_digest=None)
    task = transfer.SendTaskBase(params)
    session.kv_tasks.append(task)
    write = SimpleNamespace(op=transfer.TransferOp.WRITE, remote_name="gen1", dst_descs=[])

    def write_to_gen1() -> bool:
        sender._deregister_peer_rank(_DEREGISTER_GEN0)
        assert session.status == SessionStatus.ERROR
        assert session.wait_complete(blocking=False) is None
        assert not session.close()
        # The failed session takes no new write.
        with pytest.raises(transfer._TransferNotSubmittedError, match="failed"):
            sender._submit_transfer(task, 1, write, session=session)
        return True

    sender._agent.submit_transfer_requests.return_value = Mock(wait=write_to_gen1)
    assert sender._submit_transfer(task, 1, write, session=session) == (True, None)
    sender._agent.submit_transfer_requests.assert_called_once_with(write)
    assert session.wait_complete(blocking=False) is WaitResult.FAILED
    assert session.close()


@pytest.mark.parametrize("deadline_s", [3600.0, 0.0], ids=["in_time", "after_deadline"])
def test_receiver_shutdown_bounds_the_temporary_dealers(monkeypatch, deadline_s):
    """Each temporary dealer has its own ZeroMQ context and I/O thread.

    At most _DEREGISTER_RANK_INFO_DEALER_BATCH are open at once. None opens after the deadline.
    Every context rank here has stopped, so each dealer lingers for all of its time. Each batch
    gets a share of the deadline, so the later batches still open.
    """
    created: list[str] = []
    open_endpoints: set[str] = set()
    most_open = 0
    clock = SimpleNamespace(now=0.0)

    def stop(endpoint: str, linger_ms: int = 0) -> None:
        clock.now += linger_ms / 1000
        open_endpoints.discard(endpoint)

    def messenger(mode: str, endpoint=None) -> Mock:
        nonlocal most_open
        dealer = Mock(endpoint=endpoint)
        if mode == "DEALER":
            created.append(endpoint)
            open_endpoints.add(endpoint)
            most_open = max(most_open, len(open_endpoints))
            dealer.stop.side_effect = lambda **kwargs: stop(endpoint, **kwargs)
        return dealer

    monkeypatch.setattr(transfer, "ZMQMessenger", Mock(side_effect=messenger))
    monkeypatch.setattr(transfer, "_DEREGISTER_RANK_INFO_DEALER_BATCH", 2)
    monkeypatch.setattr(transfer, "_DEREGISTER_RANK_INFO_DEADLINE_S", deadline_s)
    registrar = Mock(self_rank_info=SimpleNamespace(instance_name="gen", instance_rank=3))
    receiver = transfer.Receiver(registrar, Mock())
    endpoints = [f"tcp://ctx{index}" for index in range(5)]
    receiver._registration_endpoints.update(endpoints)
    monkeypatch.setattr(transfer, "time", SimpleNamespace(monotonic=lambda: clock.now))
    receiver.shutdown()

    assert sorted(created) == (endpoints if deadline_s else [])
    assert most_open == (2 if deadline_s else 0)
    assert not open_endpoints


class _NixlError(Exception):
    """An agent error that is not a RuntimeError, as the pure-Python NIXL agent can raise."""


def test_a_failed_invalidation_does_not_stop_the_other_peers(sender):
    """The write count of every peer still ends when an invalidation raises."""
    sender._agent.invalidate_remote_agent.side_effect = _NixlError("agent error")
    writes = (_write_to("gen0"), _write_to("gen1"))
    with sender._counted_peer_writes(writes):
        sender._deregister_peer_rank(_DEREGISTER_GEN0)
        sender._deregister_peer_rank(_deregister(b"1"))
    assert sender._agent.invalidate_remote_agent.call_count == 2
    assert not sender._peer_transfer_counts
    # The peers stay in the cleanup inventory. A repeated departure tries again.
    assert sender._loaded_remote_agents == {"gen0", "gen1"}
    sender._agent.invalidate_remote_agent.side_effect = None
    sender._deregister_peer_rank(_DEREGISTER_GEN0)
    sender._agent.invalidate_remote_agent.assert_called_with("gen0")
    assert sender._loaded_remote_agents == {"gen1"}


def test_receiver_shutdown_reaches_the_sender_dispatch_over_zmq(cuda_free):
    """A real Receiver sends DEREGISTER_RANK_INFO to a real Sender's ROUTER socket."""
    invalidated = threading.Event()
    agent = Mock(supports_handle_retirement=False, bounce_enabled=False)
    agent.invalidate_remote_agent.side_effect = lambda name: invalidated.set()
    registrar = Mock(self_rank_info=SimpleNamespace(device_id=0, instance_rank=0))
    sender = transfer.Sender(registrar, agent)
    try:
        sender._loaded_remote_agents.add("gen3")
        receiver = transfer.Receiver(
            Mock(self_rank_info=SimpleNamespace(instance_name="gen", instance_rank=3)), Mock()
        )
        receiver._get_or_connect_dealer(sender.endpoint)
        receiver.shutdown()
        assert invalidated.wait(timeout=10), "DEREGISTER_RANK_INFO did not reach the sender"
    finally:
        sender.shutdown()
    agent.invalidate_remote_agent.assert_called_once_with("gen3")
    registrar.unregister.assert_called_once_with("gen", 3)
