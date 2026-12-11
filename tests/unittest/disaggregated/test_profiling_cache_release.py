# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Transfer drain must precede pool release, and deregistration must follow it."""

import threading
from collections.abc import Iterator
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tensorrt_llm._torch.disaggregation.kv_cache_transceiver import KvCacheTransceiver
from tensorrt_llm._torch.disaggregation.native.transfer import Sender, TransferWorker
from tensorrt_llm._torch.disaggregation.transceiver import KvCacheTransceiverV2

pytestmark = pytest.mark.cpu_only


@pytest.fixture
def worker() -> Iterator[TransferWorker]:
    worker = object.__new__(TransferWorker)
    worker._retirement_watchdog = Mock()
    worker._sender = Mock(_recover_agent=None, _unreleased_statuses=[])
    worker._receiver = Mock()
    worker._rank_info_server = Mock()
    worker._agent = Mock(bounce_enabled=False)
    worker._registered_mem = [object()]
    yield worker
    worker._retirement_watchdog.require_retired.side_effect = None
    worker.shutdown()


def test_worker_drain_retains_registration_until_shutdown(worker: TransferWorker) -> None:
    agent = worker._agent
    registered = worker._registered_mem.copy()
    worker.prepare_shutdown()
    worker.prepare_shutdown()

    worker._sender.shutdown.assert_called_once_with()
    worker._receiver.shutdown.assert_called_once_with()
    worker._rank_info_server.shutdown.assert_called_once_with()
    worker._retirement_watchdog.require_retired.assert_called_once_with()
    assert worker._agent is agent
    assert worker._registered_mem == registered
    agent.deregister_memory.assert_not_called()
    agent.shutdown.assert_not_called()

    worker.shutdown()
    worker.shutdown()
    agent.deregister_memory.assert_called_once_with(registered[0])
    agent.shutdown.assert_called_once_with()
    worker._sender.shutdown.assert_called_once_with()
    assert worker._registered_mem == []


def test_worker_drain_refusal_preserves_registration_and_can_retry(worker: TransferWorker) -> None:
    agent = worker._agent
    registered = worker._registered_mem.copy()
    worker._retirement_watchdog.require_retired.side_effect = RuntimeError("DMA still active")
    with pytest.raises(RuntimeError, match="DMA still active"):
        worker.prepare_shutdown()
    assert not getattr(worker, "_shutdown_prepared", False)
    assert worker._registered_mem == registered
    worker._sender.shutdown.assert_not_called()
    agent.deregister_memory.assert_not_called()
    agent.shutdown.assert_not_called()

    worker._retirement_watchdog.require_retired.side_effect = None
    worker.prepare_shutdown()
    assert worker._shutdown_prepared
    agent.deregister_memory.assert_not_called()


def test_transceiver_drain_refusal_preserves_sessions_and_registration(
    worker: TransferWorker,
) -> None:
    session = SimpleNamespace(
        _enforce_physical_ownership=True,
        resources_drained=Mock(return_value=False),
        close=Mock(return_value=True),
    )
    transceiver = object.__new__(KvCacheTransceiverV2)
    transceiver._init_receive_cancellation_state()
    transceiver._send_sessions = {}
    transceiver._send_reqs = {}
    transceiver._recv_sessions = {1: session}
    transceiver._recv_reqs = {1: object()}
    transceiver._transfer_worker = worker
    agent = worker._agent

    with pytest.raises(RuntimeError, match="physical resources remain active"):
        transceiver.prepare_shutdown()
    assert transceiver._recv_sessions[1] is session
    session.close.assert_not_called()
    worker._receiver.shutdown.assert_not_called()
    agent.deregister_memory.assert_not_called()

    session.resources_drained.return_value = True
    transceiver.prepare_shutdown()
    transceiver.prepare_shutdown()
    assert transceiver._recv_sessions == {}
    session.close.assert_called_once_with()
    worker._receiver.shutdown.assert_called_once_with()
    agent.deregister_memory.assert_not_called()
    assert not getattr(transceiver, "_shutdown_complete", False)

    transceiver.shutdown()
    assert transceiver._shutdown_complete
    agent.deregister_memory.assert_called_once()
    agent.shutdown.assert_called_once_with()


def test_legacy_transceiver_prepare_uses_full_shutdown() -> None:
    transceiver = SimpleNamespace(shutdown=Mock(side_effect=RuntimeError("DMA still active")))
    with pytest.raises(RuntimeError, match="DMA still active"):
        KvCacheTransceiver.prepare_shutdown(transceiver)
    transceiver.shutdown.assert_called_once_with()


def test_receiver_refusal_retries_after_real_sender_shutdown(worker: TransferWorker) -> None:
    """Retry a partial stop without deregistering memory or stopping sender twice."""
    sender = object.__new__(Sender)
    sender._sessions_lock = threading.Lock()
    sender._shutdown = False
    sender._sessions = {}
    sender._pending_settlements = []
    sender._messenger = Mock()
    sender._send_task_queues = []
    sender._worker_threads = []
    sender._loaded_remote_agents_lock = threading.Lock()
    sender._loaded_remote_agents = set()
    sender._dealers = {}
    worker._sender = sender
    agent = worker._agent
    worker._receiver.shutdown.side_effect = [RuntimeError("receiver busy"), None]
    with pytest.raises(RuntimeError, match="receiver busy"):
        worker.prepare_shutdown()
    assert sender._shutdown
    assert not getattr(worker, "_shutdown_prepared", False)
    agent.deregister_memory.assert_not_called()
    worker.prepare_shutdown()
    assert worker._shutdown_prepared
    sender._messenger.stop.assert_called_once_with()
    agent.deregister_memory.assert_not_called()


def test_sleep_prepare_is_reversible_until_workers_stop(worker: TransferWorker) -> None:
    sender = worker._sender
    sender._sessions_lock = threading.Lock()
    sender._peer_requests_lock = threading.Lock()
    sender._shutdown_requested = sender._agent_failed = False
    sender._ownership_poisoned = None
    worker._receiver._ownership_poisoned = None
    sender._sessions = {}
    sender._peer_requests = {}
    sender._pending_session_quiescence = {}
    sender._send_task_queues = []
    sender._pending_settlements = []
    sender._worker_threads = []
    sender._messenger.listener_alive = False
    worker._receiver._messenger.listener_alive = False
    worker._rank_info_server._messenger.listener_alive = False
    worker._receiver._sessions_lock = threading.Lock()
    worker._receiver._sessions = {1: object()}
    worker._receiver._unproven_sleep_retirement = False
    with pytest.raises(RuntimeError, match="unretired receives"):
        worker.prepare_sleep()
    assert not sender._sleep_fenced
    worker._receiver._sessions.clear()
    worker.prepare_sleep()
    assert sender._sleep_fenced
    worker.abort_sleep()
    assert not sender._sleep_fenced
    sender.shutdown.assert_not_called()
    worker.prepare_sleep()
    worker.stop_for_sleep()
    agent = worker._agent
    agent.deregister_memory.assert_not_called()
    registration = worker._registered_mem[0]
    agent.deregister_memory.side_effect = RuntimeError("registration still pinned")
    with pytest.raises(RuntimeError, match="registration still pinned"):
        worker.release_after_kv_unmap()
    assert worker._registered_mem == [registration]
    agent.shutdown.assert_not_called()
    agent.deregister_memory.side_effect = None
    worker.release_after_kv_unmap()
    assert not worker._registered_mem
    agent.shutdown.assert_called_once()


def test_resumed_rank_metadata_requires_the_complete_new_generation() -> None:
    transceiver = object.__new__(KvCacheTransceiverV2)
    transceiver._transport_state = "registering"
    transceiver._initial_instance_name = "ctx"
    transceiver._instance_name = "ctx_e1"
    transceiver._layer_num_per_pp = [4]
    transceiver._mapping = SimpleNamespace(world_size=2)
    transceiver._transfer_worker = Mock()
    transceiver._shutdown_complete = True
    records = [(1, "ctx_e1", "send-1", ""), (0, "ctx_e1", "send-0", "tcp://ctx:1#ctx_e1")]
    with pytest.raises(RuntimeError, match="generation"):
        transceiver.publish_wake_endpoints(records[:1])
    with pytest.raises(RuntimeError, match="generation"):
        transceiver.publish_wake_endpoints([records[0], (0, "ctx", "stale", "tcp://ctx:1")])
    transceiver.publish_wake_endpoints(records)
    transceiver._transfer_worker.populate_instance_and_rank_info.assert_called_once_with(
        ["send-0", "send-1"], [4]
    )
    assert transceiver._context_info_endpoint == "tcp://ctx:1#ctx_e1"
    assert transceiver._transport_state == "ready"


def test_rebound_listener_rejects_queued_messages_for_earlier_generations():
    from tensorrt_llm._torch.disaggregation.native.messenger import ZMQMessenger

    observed = []
    with ZMQMessenger("ROUTER", "tcp://127.0.0.1:*", generation="ctx_e2_") as server:

        def echo(message):
            observed.append(message[1:])
            server.send([message[0], b"ack"])

        server.start_listener(echo)
        address = server.endpoint.partition("#")[0]
        with ZMQMessenger("DEALER", address) as stale:
            # One dealer preserves FIFO order across the old and current frames.
            stale.send([b"REQUEST_DATA"])
            stale.send([b"ctx_e1_", b"REGISTER_RANK_INFO"])
            stale.send([b"ctx_e2_", b"CURRENT"])
            assert stale.receive(timeout_ms=2000) == [b"ack"]
        with ZMQMessenger("DEALER", server.endpoint) as current:
            assert current.try_send([b"CANCEL_SESSION"])
            assert current.receive(timeout_ms=2000) == [b"ack"]
    assert observed == [[b"CURRENT"], [b"CANCEL_SESSION"]]


def test_resident_sender_rejects_previous_registration_and_queued_publication():
    from tensorrt_llm._torch.disaggregation.native.transfer import RecvReqInfo

    sender = object.__new__(Sender)
    sender._shutdown = True  # The bare test sender has no background workers to shut down.
    sender._sessions_lock = threading.Lock()
    sender._sessions = {}
    sender._pre_cancelled_rids = set()
    sender._retired_rids = {}
    sender._peer_transfer_counts = {}
    sender._loaded_remote_agents = {"gen0"}
    sender._remote_agent_descriptors = {"gen0": b"old"}
    sender._deferred_remote_agents = {}
    sender._agent = Mock()
    sender._registrar = Mock()
    sender._save_peer_req_info = Mock()
    assert sender._advance_peer_epoch_locked("gen_e1_", 0)
    sender._agent.invalidate_remote_agent.assert_called_once_with("gen0")
    sender._registrar.unregister.assert_called_once_with("gen", 0)
    assert not sender._advance_peer_epoch_locked("gen", 0)
    assert sender._advance_peer_epoch_locked("gen_e2_", 0)
    assert not sender._advance_peer_epoch_locked("gen_e1_", 0)
    old = RecvReqInfo(
        sender_req_id=7,
        unique_rid=7,
        instance_name="gen_e1_",
        instance_rank=0,
        block_ids_per_layer_groups=[],
    )
    from tensorrt_llm._torch.disaggregation.native.transfer import _KV_RESULT_REPORT_TOKEN_BYTES

    sender._respond_with_kv(
        b"dealer", [b"REQUEST_DATA", old.to_bytes(), b"x" * _KV_RESULT_REPORT_TOKEN_BYTES]
    )
    sender._save_peer_req_info.assert_not_called()
    old.instance_name = "gen_e2_"
    sender._respond_with_kv(
        b"dealer", [b"REQUEST_DATA", old.to_bytes(), b"x" * _KV_RESULT_REPORT_TOKEN_BYTES]
    )
    sender._save_peer_req_info.assert_called_once()
    assert sender._save_peer_req_info.call_args.args[0].instance_name == "gen_e2_"


def test_resident_dealers_release_superseded_generations():
    from concurrent.futures import ThreadPoolExecutor

    from tensorrt_llm._torch.disaggregation.native.messenger import ZMQMessenger
    from tensorrt_llm._torch.disaggregation.native.transfer import Receiver

    sender = object.__new__(Sender)
    sender._shutdown = True
    sender._sessions_lock = threading.Lock()
    sender._thread_local = threading.local()
    sender._dealers = {}
    receiver = object.__new__(Receiver)
    receiver._shutdown = True
    receiver._sessions_lock = threading.Lock()
    receiver._dealers = {}

    def round_trip(get_dealer, endpoint):
        dealer = get_dealer(endpoint)
        dealer.send([b"probe"])
        assert dealer.receive(timeout_ms=2000) == [b"ack"]
        return dealer

    previous = []
    stale: str | None = None
    try:
        with ThreadPoolExecutor(max_workers=1) as worker:
            for epoch in range(4):
                generation = f"peer_e{epoch}_"
                with ZMQMessenger("ROUTER", "tcp://127.0.0.1:*", generation=generation) as peer:
                    peer.start_listener(lambda message: peer.send([message[0], b"ack"]))
                    handles = [
                        round_trip(receiver._get_or_connect_dealer, peer.endpoint),
                        round_trip(sender._get_or_connect_dealer, peer.endpoint),
                        worker.submit(
                            round_trip, sender._get_or_connect_thread_dealer, peer.endpoint
                        ).result(),
                    ]
                    assert len(receiver._dealers) == len(sender._dealers) == 1
                    for old in previous:
                        assert old._context.closed
                    previous = handles
                    if epoch == 0:
                        stale = peer.endpoint
            assert stale is not None
            with pytest.raises(RuntimeError, match="retired"):
                receiver._get_or_connect_dealer(stale)
            worker.submit(handles[2].stop).result()
    finally:
        for dealer in previous:
            dealer.stop()


def test_cold_restart_on_same_port_forces_new_rank_info():
    from unittest.mock import patch

    from tensorrt_llm._torch.disaggregation.native import transfer

    receiver = object.__new__(transfer.Receiver)
    receiver._shutdown = True
    receiver._sessions_lock = threading.Lock()
    receiver._rank_info_timeout_s = 0.25
    receiver._rank_info_auth_key = None
    receiver._registrar = Mock()
    receiver._sender_ep_instance_map = {}
    receiver._incompatible_peers = {}
    receiver._context_first_incompatible_peers = {}

    from tensorrt_llm._torch.disaggregation.native.rank_info import NATIVE_TRANSFER_PROTOCOL_VERSION

    def rank_info(raw):
        return Mock(
            instance_name=raw.decode(),
            instance_rank=0,
            sender_endpoints=[],
            protocol_version=NATIVE_TRANSFER_PROTOCOL_VERSION,
        )

    with (
        patch.object(transfer.RankInfo, "from_bytes", side_effect=rank_info),
        patch.object(transfer.MambaPolicy, "validate_peer_compatible"),
        patch.object(transfer.AttentionPolicy, "validate_peer_compatible"),
    ):
        port = 0
        stale = None
        for instance in ("old-launch", "new-launch"):
            info = Mock()
            info.to_bytes.return_value = instance.encode()
            server = transfer.RankInfoServer(info, "127.0.0.1", port, generation=instance)
            try:
                endpoint = server.endpoint
                port = int(endpoint.partition("#")[0].rsplit(":", 1)[1])
                params = SimpleNamespace(ctx_info_endpoint=endpoint)
                assert receiver._get_sender_info(params).instance_name == instance
                assert list(receiver._sender_ep_instance_map) == [endpoint]
                if instance == "old-launch":
                    receiver._registrar.unregister.assert_not_called()
                    stale = params
                else:
                    receiver._registrar.unregister.assert_called_once_with("old-launch", 0)
                    assert stale is not None
                    with pytest.raises(transfer.RankInfoAuthenticationError, match="timed out"):
                        receiver._get_sender_info(stale)
            finally:
                server.shutdown()


def test_standby_fleet_uses_shared_ucx_progress(monkeypatch):
    from tensorrt_llm._torch.disaggregation.native import transfer

    agent = Mock()
    agent.normalize_backend.side_effect = lambda backend: backend
    monkeypatch.setattr(transfer, "NixlTransferAgent", agent)
    for var in (
        "TRTLLM_STANDBY_ROLE",
        "TRTLLM_NIXL_KVCACHE_BACKEND",
        "TRTLLM_NIXL_NUM_THREADS",
    ):
        monkeypatch.delenv(var, raising=False)

    def make():
        transfer._create_nixl_agent("peer", 0, 1)
        return agent.call_args.kwargs["num_threads"]

    assert make() == 8
    monkeypatch.setenv("TRTLLM_NIXL_NUM_THREADS", "0")
    assert make() == 0
    monkeypatch.delenv("TRTLLM_NIXL_NUM_THREADS")
    for role in ("active", "standby"):
        monkeypatch.setenv("TRTLLM_STANDBY_ROLE", role)
        assert make() == 0
    monkeypatch.setenv("TRTLLM_NIXL_NUM_THREADS", "8")
    with pytest.raises(ValueError, match="requires TRTLLM_NIXL_NUM_THREADS=0"):
        make()
    monkeypatch.setenv("TRTLLM_NIXL_KVCACHE_BACKEND", "LIBFABRIC")
    assert make() == 8
