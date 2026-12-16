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

A context rank then takes no new write to it, drops its state for it, and invalidates its transfer
agent entry when the last write to it ends.
"""

import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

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
def make_sender(monkeypatch, cuda_free):
    monkeypatch.setenv("TRTLLM_NIXL_KVCACHE_BACKEND", "UCX")
    monkeypatch.setattr(transfer.NixlTransferAgent, "supports_handle_retirement", True)
    monkeypatch.setattr(transfer.Sender, "_start_listener", Mock())
    monkeypatch.setattr(threading.Thread, "start", Mock())
    monkeypatch.setattr(transfer, "ZMQMessenger", Mock())

    def make() -> transfer.Sender:
        agent = Mock(supports_handle_retirement=True, bounce_enabled=False)
        registrar = Mock(self_rank_info=SimpleNamespace(device_id=0, instance_rank=0))
        sender = transfer.Sender(registrar, agent)
        sender.shutdown = Mock()  # The fixture starts no sockets or worker threads.
        sender._loaded_remote_agents.update({"gen0", "gen1"})
        sender._remote_agent_descriptors.update(gen0=b"desc0", gen1=b"desc1")
        return sender

    return make


def _write_to(name: str) -> SimpleNamespace:
    return SimpleNamespace(remote_name=name)


def test_idle_departed_peer_is_pruned_and_invalidated(make_sender):
    sender = make_sender()
    for name, value in _PEER_CACHES.items():
        getattr(sender, name).update(gen0=value, gen1=value)
    sender._deregister_peer_rank(_DEREGISTER_GEN0)

    sender._agent.invalidate_remote_agent.assert_called_once_with("gen0")
    assert sender._loaded_remote_agents == {"gen1"}
    # Neither a deferred reload nor agent recovery can load the departed peer again.
    for name in _PEER_CACHES:
        assert set(getattr(sender, name)) == {"gen1"}, name
    sender._registrar.unregister.assert_called_once_with("gen", 0)
    assert not sender._departed_peers


def test_departed_peer_is_invalidated_after_its_writes_end(make_sender):
    sender = make_sender()
    with sender._peer_transfers((_write_to("gen0"),)):
        sender._deregister_peer_rank(_DEREGISTER_GEN0)
        sender._agent.invalidate_remote_agent.assert_not_called()
        assert set(sender._remote_agent_descriptors) == {"gen1"}
        # No new write starts on a departed peer.
        with pytest.raises(transfer._TransferNotSubmittedError, match="gen0 deregistered"):
            with sender._peer_transfers((_write_to("gen0"),)):
                pass
        # Other peers are not affected.
        with sender._peer_transfers((_write_to("gen1"),)):
            pass
    sender._agent.invalidate_remote_agent.assert_called_once_with("gen0")
    assert sender._loaded_remote_agents == {"gen1"}
    assert not sender._departed_peers


@pytest.mark.parametrize("owned", [False, True], ids=["not_owned", "owned"])
def test_write_in_flight_delays_the_invalidation_without_peer_refresh(make_sender, owned):
    sender = make_sender()
    # Profiles with physical ownership never refresh peers; departure still counts every write.
    sender._peer_refresh_enabled = False
    task = SimpleNamespace(
        _enforce_physical_ownership=owned, retire_unsubmitted_physical_operation=Mock()
    )
    counts_during_write: list[dict] = []

    def submit(*_args):
        counts_during_write.append(dict(sender._peer_transfer_counts))
        sender._deregister_peer_rank(_DEREGISTER_GEN0)
        sender._agent.invalidate_remote_agent.assert_not_called()
        with pytest.raises(transfer._TransferNotSubmittedError, match="gen0 deregistered"):
            sender._submit_transfer(task, 1, _write_to("gen0"))
        return True, None

    sender._submit_fallback_transfer = submit
    assert sender._submit_transfer(task, 0, _write_to("gen0")) == (True, None)
    assert counts_during_write == [{"gen0": 1}]
    sender._agent.invalidate_remote_agent.assert_called_once_with("gen0")
    assert not sender._peer_transfer_counts
    assert not sender._departed_peers
    # A rejected owned write gives its physical operation back unsubmitted.
    if owned:
        task.retire_unsubmitted_physical_operation.assert_called_once_with(1)
    else:
        task.retire_unsubmitted_physical_operation.assert_not_called()


def test_registration_supersedes_departure(make_sender, monkeypatch):
    sender = make_sender()
    rank_info = SimpleNamespace(instance_name="gen", instance_rank=0, transfer_engine_info=b"new")
    monkeypatch.setattr(transfer.RankInfo, "from_bytes", Mock(return_value=rank_info))
    with sender._peer_transfers((_write_to("gen0"),)):
        sender._deregister_peer_rank(_DEREGISTER_GEN0)
        # The rank comes back under the same name before its old writes end.
        sender._register_peer_rank(b"", [transfer.MessageType.REGISTER_RANK_INFO, b""])
        assert not sender._departed_peers
    # The new descriptor replaces the old one once the old writes end.
    sender._agent.invalidate_remote_agent.assert_called_once_with("gen0")
    sender._agent.load_remote_agent.assert_called_once_with("gen0", b"new")
    assert sender._remote_agent_descriptors["gen0"] == b"new"
    assert sender._loaded_remote_agents == {"gen0", "gen1"}


def test_registrar_forgets_every_cache_of_the_departed_rank():
    registrar = object.__new__(PeerRegistrar)
    for cache in (
        "_peer_ri_cache",
        "_peer_ext_cache",
        "_aux_transfer_layout_cache",
        "_lg_pool_mapping_cache",
    ):
        setattr(registrar, cache, {"gen0": object(), "gen1": object()})
    registrar._kv_map_cache = {("gen0", (0, 0), (0, 0)): object(), ("gen1", (0, 0), (0, 0)): 1}
    registrar._overlap_cache = {("gen", 0, 0): object(), ("gen", 1, 0): object()}

    registrar.unregister("gen", 0)
    for cache in (
        "_peer_ri_cache",
        "_peer_ext_cache",
        "_aux_transfer_layout_cache",
        "_lg_pool_mapping_cache",
    ):
        assert set(getattr(registrar, cache)) == {"gen1"}, cache
    assert [key[0] for key in registrar._kv_map_cache] == ["gen1"]
    assert list(registrar._overlap_cache) == [("gen", 1, 0)]


@pytest.fixture
def make_receiver(monkeypatch):
    dealers: dict[str, Mock] = {}

    def messenger(mode: str, endpoint=None) -> Mock:
        dealer = Mock(endpoint=endpoint)
        dealer.try_send.return_value = endpoint != "tcp://busy"
        if mode == "DEALER":
            dealers[endpoint] = dealer
        return dealer

    monkeypatch.setattr(transfer, "ZMQMessenger", Mock(side_effect=messenger))

    def make() -> transfer.Receiver:
        registrar = Mock(self_rank_info=SimpleNamespace(instance_name="gen", instance_rank=3))
        receiver = transfer.Receiver(registrar, Mock())
        for endpoint in ("tcp://a", "tcp://busy"):
            receiver._get_or_connect_dealer(endpoint)
        # Agent recovery clears this map but keeps the dealers; tcp://b has no dealer yet.
        receiver._sender_ep_instance_map["ctx"] = SimpleNamespace(
            sender_endpoints=["tcp://a", "tcp://b"]
        )
        return receiver

    return make, dealers


def test_receiver_shutdown_deregisters_from_every_context_rank(make_receiver):
    make, dealers = make_receiver
    make().shutdown()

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
