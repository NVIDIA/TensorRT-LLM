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

from tensorrt_llm._torch.disaggregation.base.transfer import SessionStatus
from tensorrt_llm._torch.disaggregation.native import transfer
from tensorrt_llm._torch.disaggregation.native.peer import PeerRegistrar

pytestmark = pytest.mark.cpu_only

_DEREGISTER_GEN0 = [transfer.MessageType.DEREGISTER_RANK_INFO, b"gen", b"0"]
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


# The peer-refresh lease and the plain write count are the two ways that a write counts toward its
# peer.
@pytest.mark.parametrize("peer_refresh", [True, False], ids=["peer_refresh", "counted"])
def test_departed_peer_is_invalidated_after_its_last_write(sender, peer_refresh):
    sender._peer_refresh_enabled = peer_refresh
    task = SimpleNamespace(
        _enforce_physical_ownership=False, retire_unsubmitted_physical_operation=Mock()
    )

    def submit(*_args):
        for name, value in _PEER_CACHES.items():
            getattr(sender, name).update(gen0=value, gen1=value)
        sender._deregister_peer_rank(_DEREGISTER_GEN0)
        sender._agent.invalidate_remote_agent.assert_not_called()
        # The departed peer takes no new write. Other peers are not affected.
        with pytest.raises(transfer._TransferNotSubmittedError, match="gen0 deregistered"):
            sender._submit_transfer(task, 1, _write_to("gen0"))
        with sender._counted_peer_writes((_write_to("gen1"),)):
            pass
        return True, None

    sender._submit_fallback_transfer = submit
    assert sender._submit_transfer(task, 0, _write_to("gen0")) == (True, None)
    sender._agent.invalidate_remote_agent.assert_called_once_with("gen0")
    assert sender._loaded_remote_agents == {"gen1"}
    # Neither a deferred reload nor agent recovery can load the departed peer again.
    for name in _PEER_CACHES:
        assert set(getattr(sender, name)) == {"gen1"}, name
    sender._registrar.unregister.assert_called_once_with("gen", 0)
    assert not sender._peer_transfer_counts
    task.retire_unsubmitted_physical_operation.assert_not_called()

    # A peer without a write in flight is invalidated at once.
    sender._deregister_peer_rank([transfer.MessageType.DEREGISTER_RANK_INFO, b"gen", b"1"])
    sender._agent.invalidate_remote_agent.assert_called_with("gen1")
    assert not sender._loaded_remote_agents
    assert list(sender._departed_peers) == ["gen0", "gen1"]


@pytest.mark.parametrize("profile", ["_enforce_physical_ownership", "_context_first_ownership"])
def test_owned_profiles_keep_a_departed_peer_loaded_until_shutdown(sender, profile):
    """An in-doubt handle to the peer can outlive its last write; Sender.shutdown invalidates it."""
    setattr(sender, profile, True)
    sender._peer_refresh_enabled = False
    task = SimpleNamespace(
        _enforce_physical_ownership=True, retire_unsubmitted_physical_operation=Mock()
    )

    def submit(*_args):
        sender._deregister_peer_rank(_DEREGISTER_GEN0)
        return True, None

    sender._submit_fallback_transfer = submit
    assert sender._submit_transfer(task, 0, _write_to("gen0")) == (True, None)
    sender._deregister_peer_rank([transfer.MessageType.DEREGISTER_RANK_INFO, b"gen", b"1"])
    sender._agent.invalidate_remote_agent.assert_not_called()
    assert sender._loaded_remote_agents == {"gen0", "gen1"}
    # The departed peer still takes no new write, and the owned write gives its physical
    # operation back unsubmitted.
    with pytest.raises(transfer._TransferNotSubmittedError, match="gen0 deregistered"):
        sender._submit_transfer(task, 1, _write_to("gen0"))
    task.retire_unsubmitted_physical_operation.assert_called_once_with(1)

    # The real shutdown. The fixture started no worker thread, so there is none to join.
    del sender.shutdown
    sender._worker_threads = []
    sender.shutdown()
    invalidated = sender._agent.invalidate_remote_agent.call_args_list
    assert sorted(invalidation.args[0] for invalidation in invalidated) == ["gen0", "gen1"]
    assert not sender._loaded_remote_agents


def test_late_registration_of_a_departed_peer_is_ignored(sender, monkeypatch):
    """A REGISTER_RANK_INFO on another connection can arrive after the departure of its rank."""
    rank_info = SimpleNamespace(instance_name="gen", instance_rank=0, transfer_engine_info=b"new")
    monkeypatch.setattr(transfer.RankInfo, "from_bytes", Mock(return_value=rank_info))
    sender._messenger = Mock()
    with sender._peer_transfers((_write_to("gen0"),)):
        sender._deregister_peer_rank(_DEREGISTER_GEN0)
        sender._register_peer_rank(b"route", [transfer.MessageType.REGISTER_RANK_INFO, b""])
    # The pool of the stopped rank is not loaded again, and the old entry goes after its last write.
    sender._registrar.register.assert_not_called()
    sender._agent.load_remote_agent.assert_not_called()
    assert "gen0" not in sender._remote_agent_descriptors
    assert "gen0" not in sender._deferred_remote_agents
    sender._agent.invalidate_remote_agent.assert_called_once_with("gen0")
    assert sender._loaded_remote_agents == {"gen1"}
    sender._messenger.send.assert_called_once_with(
        [b"route", transfer.MessageType.REGISTER_RANK_INFO_RETRYABLE_ERROR]
    )


def test_departed_peers_are_bounded(sender, monkeypatch):
    monkeypatch.setattr(transfer, "_DEPARTED_PEER_LIMIT", 2)
    for rank in (b"0", b"1", b"2"):
        sender._deregister_peer_rank([transfer.MessageType.DEREGISTER_RANK_INFO, b"gen", rank])
    assert list(sender._departed_peers) == ["gen1", "gen2"]


def test_the_limit_never_evicts_a_departed_peer_with_writes_in_flight(sender, monkeypatch):
    """An evicted peer would take new writes, and its last write would not invalidate it."""
    monkeypatch.setattr(transfer, "_DEPARTED_PEER_LIMIT", 2)
    sender._peer_refresh_enabled = False
    task = SimpleNamespace(
        _enforce_physical_ownership=False, retire_unsubmitted_physical_operation=Mock()
    )
    with sender._counted_peer_writes((_write_to("gen0"),)):
        for rank in (b"0", b"1", b"2", b"3"):
            sender._deregister_peer_rank([transfer.MessageType.DEREGISTER_RANK_INFO, b"gen", rank])
        assert list(sender._departed_peers) == ["gen0", "gen3"]
        with pytest.raises(transfer._TransferNotSubmittedError, match="gen0 deregistered"):
            sender._submit_transfer(task, 0, _write_to("gen0"))
    assert sender._agent.invalidate_remote_agent.call_args_list == [call("gen1"), call("gen0")]
    assert sender._loaded_remote_agents == set()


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


def test_departure_fails_the_live_sessions_that_wait_for_the_rank(sender):
    """A live session cannot complete without its departed peer, so it fails at once."""
    _register_gen0_and_gen1(sender)
    saved = {rank: _save_request(sender, 7, "gen", rank) for rank in (0, 1)}
    live = transfer.TxSession(
        7, transfer.DisaggregatedParams(disagg_request_id=7), sender, prompt_embeds_digest=None
    )
    assert live.status == SessionStatus.READY
    _save_request(sender, 8, "gen", 0)
    finished = Mock(spec=transfer.TxSession, status=SessionStatus.TRANSFERRED)
    sender._sessions[8] = finished
    _save_request(sender, 9, "other", 0)
    other = Mock(spec=transfer.TxSession, status=SessionStatus.READY)
    sender._sessions[9] = other

    sender._deregister_peer_rank(_DEREGISTER_GEN0)

    assert live.status == SessionStatus.ERROR
    assert "generation peer gen0 deregistered" in str(live.exception)
    finished.set_exception.assert_not_called()
    other.set_exception.assert_not_called()
    # The saved requests stay, so the session retirement still reaches every peer.
    assert sender._get_req_info(7) == saved


# The departed rank is gen0. Its request arrived first, last, or alone.
@pytest.mark.parametrize(
    "saved_ranks", [(0, 1), (1, 0), (0,)], ids=["departed_first", "departed_last", "departed_only"]
)
def test_a_later_send_to_a_departed_rank_fails_its_task_and_reaches_the_other_ranks(
    sender, saved_ranks
):
    """The request has no session yet when the rank departs, for example while it waits.

    It can never complete, so it stops its wait in any arrival order. Its first write to the
    departed rank fails it.
    """
    _register_gen0_and_gen1(sender)
    for rank in saved_ranks:
        _save_request(sender, 7, "gen", rank)
    assert sender.has_all_peer_req_infos(7) is (len(saved_ranks) == 2)
    sender._deregister_peer_rank(_DEREGISTER_GEN0)
    assert sender.has_all_peer_req_infos(7)

    def build_aux_write_meta(_task, info):
        # Like the real builder, look up the RankInfo of the peer first.
        sender._registrar.get_peer_rank_info(info.instance_name, info.instance_rank)
        return SimpleNamespace(peer_rank=info.instance_rank)

    sender._build_aux_write_meta = build_aux_write_meta
    sender._enqueue = Mock()
    task = transfer.AuxSendTask(transfer.DisaggregatedParams(disagg_request_id=7), slot=None)

    sender.dispatch_task(task, dict(sender._get_req_info(7)))

    assert task.status == transfer.TaskStatus.ERROR
    enqueued_ranks = [enqueued.args[0].peer_rank for enqueued in sender._enqueue.call_args_list]
    assert enqueued_ranks == [rank for rank in saved_ranks if rank != 0]


class _NixlError(Exception):
    """An agent error that is not a RuntimeError, as the pure-Python NIXL agent can raise."""


def test_a_failed_invalidation_does_not_stop_the_other_peers(sender):
    """The write count of every peer still ends when an invalidation raises."""
    sender._agent.invalidate_remote_agent.side_effect = _NixlError("agent error")
    writes = (_write_to("gen0"), _write_to("gen1"))
    with sender._counted_peer_writes(writes):
        sender._deregister_peer_rank(_DEREGISTER_GEN0)
        sender._deregister_peer_rank([transfer.MessageType.DEREGISTER_RANK_INFO, b"gen", b"1"])
    assert sender._agent.invalidate_remote_agent.call_count == 2
    assert not sender._peer_transfer_counts


def test_registrar_forgets_every_cache_of_the_departed_rank():
    registrar = object.__new__(PeerRegistrar)
    caches = (
        "_peer_ri_cache",
        "_peer_ext_cache",
        "_aux_transfer_layout_cache",
        "_lg_pool_mapping_cache",
    )
    for cache in caches:
        setattr(registrar, cache, {"gen0": 0, "gen1": 1})
    registrar._kv_map_cache = {("gen0", (0, 0), (0, 0)): 0, ("gen1", (0, 0), (0, 0)): 1}
    registrar._overlap_cache = {("gen", 0, 0): 0, ("gen", 1, 0): 1}

    registrar.unregister("gen", 0)
    for cache in caches:
        assert set(getattr(registrar, cache)) == {"gen1"}, cache
    assert [key[0] for key in registrar._kv_map_cache] == ["gen1"]
    assert list(registrar._overlap_cache) == [("gen", 1, 0)]


def test_receiver_shutdown_deregisters_from_every_context_rank(monkeypatch):
    dealers: dict[str, Mock] = {}

    def messenger(mode: str, endpoint=None) -> Mock:
        dealer = Mock(endpoint=endpoint)
        dealer.try_send.return_value = endpoint != "tcp://busy"
        if mode == "DEALER":
            dealers[endpoint] = dealer
        return dealer

    monkeypatch.setattr(transfer, "ZMQMessenger", Mock(side_effect=messenger))
    registrar = Mock(self_rank_info=SimpleNamespace(instance_name="gen", instance_rank=3))
    receiver = transfer.Receiver(registrar, Mock())
    for endpoint in ("tcp://a", "tcp://busy"):
        receiver._get_or_connect_dealer(endpoint)
    # tcp://b got a registration, but no request yet, so it has no dealer.
    receiver._registration_endpoints.update({"tcp://a", "tcp://b"})
    receiver.shutdown()

    assert set(dealers) == {"tcp://a", "tcp://busy", "tcp://b"}
    for dealer in dealers.values():
        dealer.try_send.assert_called_once_with(
            [transfer.MessageType.DEREGISTER_RANK_INFO, b"gen", b"3"]
        )
    # A queued message gets the rest of the deadline to reach its context rank.
    for endpoint in ("tcp://a", "tcp://b"):
        (linger_ms,) = dealers[endpoint].stop.call_args.kwargs.values()
        assert 0 <= linger_ms <= transfer._DEREGISTER_RANK_INFO_DEADLINE_S * 1000
    dealers["tcp://busy"].stop.assert_called_once_with()


def test_receiver_shutdown_deregisters_from_a_rank_whose_registration_got_no_reply(monkeypatch):
    """The context rank can apply a REGISTER_RANK_INFO whose reply never arrives."""
    sent: list[tuple[str, list[bytes]]] = []

    def messenger(mode: str, endpoint=None) -> Mock:
        dealer = Mock(endpoint=endpoint)
        dealer.receive.return_value = [b"rank-info"]
        dealer.try_send.side_effect = lambda message: sent.append((endpoint, message)) or True
        return dealer

    def no_reply(_dealers, *, deadline, blocking):
        raise TimeoutError("no reply")
        yield  # A generator, like the real receive_ready_replies.

    monkeypatch.setattr(transfer, "ZMQMessenger", Mock(side_effect=messenger))
    monkeypatch.setattr(transfer, "receive_ready_replies", no_reply)
    sender_info = SimpleNamespace(sender_endpoints=["tcp://ctx0", "tcp://ctx1"], page_table=None)
    monkeypatch.setattr(transfer.RankInfo, "from_bytes", Mock(return_value=sender_info))
    monkeypatch.setattr(transfer, "validate_protocol_version", Mock())
    monkeypatch.setattr(transfer.MambaPolicy, "validate_peer_compatible", Mock())
    monkeypatch.setattr(transfer.AttentionPolicy, "validate_peer_compatible", Mock())
    registrar = Mock(self_rank_info=Mock(instance_name="gen", instance_rank=3))
    receiver = transfer.Receiver(registrar, Mock())

    with pytest.raises(transfer.PeerRegistrationError, match="timed out"):
        receiver._get_sender_info(transfer.DisaggregatedParams(ctx_info_endpoint="ctx-info"))
    receiver.shutdown()

    message = [transfer.MessageType.DEREGISTER_RANK_INFO, b"gen", b"3"]
    assert sorted(sent) == [("tcp://ctx0", message), ("tcp://ctx1", message)]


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
