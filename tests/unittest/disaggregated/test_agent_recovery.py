# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import queue
import threading
import weakref
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from tensorrt_llm._torch.disaggregation.native import transfer
from tensorrt_llm._torch.disaggregation.native.kv_sleep import SleepWriterTracker
from tensorrt_llm._torch.disaggregation.nixl._agent_cpp import (
    BindingsNixlTransferStatus,
    TransferState,
)
from tensorrt_llm._torch.disaggregation.transceiver import KvCacheTransceiverV2
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest, LlmRequestType, SamplingConfig
from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
from tensorrt_llm.bindings.executor import FinishReason

pytestmark = pytest.mark.cpu_only


@pytest.fixture
def worker(monkeypatch):
    sender = object.__new__(transfer.Sender)
    sender.__dict__.update(
        _agent=Mock(),
        shutdown=Mock(),  # No sender sockets or worker threads are started by this fixture.
        _agent_failed=True,
        _agent_generation=0,
        _context_first_ownership=False,
        _enforce_physical_ownership=False,
        _admission_lock=threading.Lock(),
        _agent_operation_gate=transfer._AgentOperationGate(),
        _recovery_fatal_callback=Mock(),
        _retirement_timeout_s=1,
        _recover_agent=Mock(),
        _loaded_remote_agents_lock=threading.Lock(),
        _loaded_remote_agents={"decode11"},
        _remote_agent_descriptors={"decode11": b"peer"},
        _peer_kv_bindings=transfer.PeerBindingRefresh(),
        _deferred_remote_agents={},
        _peer_transfer_counts={},
        _device_id=0,
        _registrar=Mock(),
        _unreleased_statuses=[],
        _shutdown_requested=False,
    )
    worker = object.__new__(transfer.TransferWorker)
    worker.__dict__.update(
        shutdown=Mock(),
        _agent=sender._agent,
        _sender=sender,
        _receiver=SimpleNamespace(
            _agent=sender._agent,
            _sessions_lock=threading.Lock(),
            _sessions={},
            _sleep_tracker=None,
            _sender_ep_instance_map={"ctx": object()},
            _kv_binding_version=0,
        ),
        _config=SimpleNamespace(
            device_id=0,
            agent_num_threads=8,
            enable_kv_sleep=False,
            agent_buffer_size_mb=17,
            agent_bounce_params=None,
            agent_progress_thread_delay_us=2000,
            agent_num_workers=2,
            agent_enable_numa_affinity=True,
            kv_cache_manager=SimpleNamespace(mapping=SimpleNamespace(rank=0, world_size=1)),
        ),
        _rank_info=SimpleNamespace(
            instance_name="ctx", instance_rank=0, transfer_engine_info=b"old"
        ),
        _registered_mem=[object(), object()],
        _agent_recovery_lock=threading.Lock(),
        _agent_recovery_stop=threading.Event(),
        _agent_recovery_thread=None,
    )
    replacement = Mock()
    replacement.get_local_agent_desc.return_value = b"new"
    monkeypatch.setenv("TLLM_NUMA_AWARE_WORKER_AFFINITY", "0")
    monkeypatch.setattr(transfer, "_create_nixl_agent", Mock(return_value=replacement))
    monkeypatch.setattr(transfer.torch.cuda, "set_device", Mock())
    monkeypatch.setattr(transfer.cudart, "cudaSetDevice", Mock(return_value=0))
    monkeypatch.setattr(transfer, "CUASSERT", Mock())
    return worker


@pytest.fixture
def task():
    return transfer.SendTaskBase(transfer.DisaggregatedParams(disagg_request_id=73))


def submit(sender, task, generation, peer="decode11"):
    request = SimpleNamespace(op=transfer.TransferOp.WRITE, remote_name=peer, dst_descs=object())
    return sender._submit_transfer(task, 11, request, agent_generation=generation)


@pytest.mark.parametrize("released", [True, False])
def test_peer_error_recovers_only_when_native_retirement_fails(worker, task, released):
    sender, old = worker._sender, worker._agent
    sender._agent_failed = False
    if not released:
        sender._peer_disconnect_failures = {"other0": 2}
    status = Mock(in_progress=False)
    status.wait.return_value, status.release.return_value = False, released
    status.last_status_str.return_value = "peer disconnected"
    old.submit_transfer_requests.return_value = status
    sender._recover_agent.side_effect = worker._recover_transfer_agent

    def shutdown():
        assert task._native_inflight == 1

    old.shutdown.side_effect = shutdown
    assert not submit(sender, task, 0)[0]
    assert task._native_inflight == 0 and not sender._unreleased_statuses
    assert not sender._agent_failed
    assert sender._agent_generation == int(not released)
    assert old.shutdown.call_count == int(not released)
    if released:
        old.invalidate_remote_agent.assert_not_called()
        assert not sender._deferred_remote_agents
    if not released:
        assert sender._peer_disconnect_failures == {"other0": 2}
        replacement = transfer._create_nixl_agent.return_value
        transfer._create_nixl_agent.assert_called_once_with(
            "ctx0",
            rank=0,
            world_size=1,
            agent_buffer_size_mb=17,
            agent_bounce_params=None,
            progress_thread_delay_us=2000,
            num_workers=2,
            enable_numa_affinity=True,
            num_threads=8,
            enable_kv_sleep=False,
        )
        assert replacement.register_memory.call_args_list == [
            call(desc) for desc in worker._registered_mem
        ]
        assert worker._agent is sender._agent is worker._receiver._agent is replacement
        assert worker._rank_info.transfer_engine_info == b"new"
        assert not worker._receiver._sender_ep_instance_map
        assert worker._recover_transfer_agent(0)  # A stale callback cannot rebuild again.
        assert not submit(sender, task, 0)[0]
    sender._agent.submit_transfer_requests.return_value = Mock(
        in_progress=False, wait=Mock(return_value=True), release=Mock(return_value=True)
    )
    assert submit(sender, task, sender._agent_generation) == (True, None)
    if not released:
        assert sender._peer_disconnect_failures == {"other0": 2}


@pytest.mark.cpu_only
@pytest.mark.parametrize(
    ("worker_affinity_env", "expected_enable_numa", "expect_warn"),
    [
        (None, False, True),
        ("1", False, True),
        ("0", True, False),
    ],
)
def test_new_agent_gates_nixl_numa_on_worker_affinity_policy(
    worker, monkeypatch, worker_affinity_env, expected_enable_numa, expect_warn
):
    if worker_affinity_env is None:
        monkeypatch.delenv("TLLM_NUMA_AWARE_WORKER_AFFINITY", raising=False)
    else:
        monkeypatch.setenv("TLLM_NUMA_AWARE_WORKER_AFFINITY", worker_affinity_env)

    create_agent = Mock(return_value=Mock())
    monkeypatch.setattr(transfer, "_create_nixl_agent", create_agent)
    warnings: list[str] = []
    monkeypatch.setattr(transfer.logger, "warning_once", lambda msg, *a, **kw: warnings.append(msg))

    worker._new_agent()
    assert create_agent.call_args.kwargs["enable_numa_affinity"] is expected_enable_numa
    assert bool(warnings) is expect_warn


@pytest.mark.parametrize("owner", ["receive", "write"])
def test_recovery_retains_owners_until_they_are_physically_retired(worker, task, owner):
    sender, old = worker._sender, worker._agent
    status, retired = Mock(in_progress=True), threading.Event()
    if owner == "receive":
        worker._receiver._sessions[73] = object()
    else:
        task._native_inflight = 1
        sender._unreleased_statuses = [(status, task, 11, retired)]
    assert not worker._recover_transfer_agent(0)
    old.shutdown.assert_not_called()
    transfer._create_nixl_agent.assert_not_called()
    if owner == "write":
        assert task._native_inflight == 1 and not retired.is_set()
    worker._receiver._sessions.clear()
    status.in_progress = False
    assert worker._recover_transfer_agent(0)
    assert task._native_inflight == 0 and not sender._agent_failed
    if owner == "write":
        assert retired.is_set()


@pytest.mark.parametrize("stage", ["cuda", "construct", "register", "late", "receive", "write"])
def test_recovery_deadline_preserves_roots_and_keeps_admission_fenced(
    worker, task, monkeypatch, stage
):
    sender, old = worker._sender, worker._agent
    factory, now = transfer._create_nixl_agent, [0.0]
    replacement, retired = factory.return_value, threading.Event()
    monkeypatch.setattr(transfer, "time", SimpleNamespace(monotonic=lambda: now[0]))

    def expire(*_args, **_kwargs):
        now[0] = 2.0
        if stage not in ("late", "receive", "write"):
            raise RuntimeError("setup failed")
        return b"new"

    if stage in ("cuda", "receive", "write"):
        transfer.torch.cuda.set_device.side_effect = expire
    elif stage == "construct":
        factory.side_effect = expire
    elif stage == "register":
        replacement.register_memory.side_effect = expire
    else:
        replacement.get_local_agent_desc.side_effect = expire
    if stage == "receive":
        worker._receiver._sessions[73] = object()
    elif stage == "write":
        task._native_inflight = 1
        sender._unreleased_statuses = [(Mock(in_progress=True), task, 11, retired)]
    worker._request_agent_recovery(0)
    thread = worker._agent_recovery_thread
    try:
        thread.join(timeout=2)
        assert not thread.is_alive()
        sender._recovery_fatal_callback.assert_called_once()
        assert sender._agent_failed and sender._agent_generation == 0
        assert worker._registered_mem and worker._rank_info.transfer_engine_info == b"old"
        if stage in ("cuda", "receive", "write"):
            factory.assert_not_called()
            old.shutdown.assert_not_called()
        if stage == "register":
            replacement.register_memory.assert_called_once()
        if stage in ("register", "late"):
            replacement.shutdown.assert_called_once()
        if stage == "write":
            assert task._native_inflight == 1 and not retired.is_set()
    finally:
        worker._agent_recovery_stop.set()
        thread.join(timeout=2)


def test_failed_peer_replay_retries_without_new_registration(worker, task, monkeypatch):
    sender = worker._sender
    now = [0.0]
    monkeypatch.setattr(transfer, "time", SimpleNamespace(monotonic=lambda: now[0]))
    sender._remote_agent_descriptors["dead0"] = b"stale"
    sender._loaded_remote_agents.add("dead0")
    replacement = transfer._create_nixl_agent.return_value

    def load(name, descriptor):
        if name == "dead0":
            raise RuntimeError("peer unavailable")

    replacement.load_remote_agent.side_effect = load
    assert worker._recover_transfer_agent(0)
    assert sender._loaded_remote_agents == {"decode11"}
    replacement.load_remote_agent.reset_mock()
    replacement.check_remote_descs.side_effect = (
        lambda name, _: name in sender._loaded_remote_agents
    )
    replacement.submit_transfer_requests.return_value = Mock(
        in_progress=False, wait=Mock(return_value=True), release=Mock(return_value=True)
    )
    assert submit(sender, task, 1) == (True, None)
    replacement.load_remote_agent.assert_not_called()
    for _ in range(2):  # Repeated demands obey the per-peer retry backoff.
        with pytest.raises(transfer._TransferNotSubmittedError):
            submit(sender, task, 1, "dead0")
    replacement.load_remote_agent.assert_called_once_with("dead0", b"stale")
    new_info = SimpleNamespace(instance_name="dead", instance_rank=0, transfer_engine_info=b"fresh")
    monkeypatch.setattr(transfer.RankInfo, "from_bytes", Mock(return_value=new_info))
    sender._register_peer_rank(b"", [transfer.MessageType.REGISTER_RANK_INFO, b""])
    replacement.load_remote_agent.assert_called_with("dead0", b"fresh")
    replacement.load_remote_agent.side_effect = None
    now[0] = 2.0
    assert submit(sender, task, 1, "dead0") == (True, None)
    replacement.load_remote_agent.assert_called_with("dead0", b"fresh")
    assert not sender._deferred_remote_agents and not sender._agent_failed


@pytest.mark.parametrize("late", [False, True])
def test_wake_registration_survives_lost_ack_and_reordered_delivery(worker, monkeypatch, late):
    sender = worker._sender
    sender._agent_failed = False
    sender._recover_agent = None
    sender._peer_refresh_enabled = True
    sender._messenger = Mock(endpoint="ctx0")
    sender._rank_info_auth_key = b"key"
    sender._loaded_remote_agents.clear()
    sender._remote_agent_descriptors.clear()
    loaded = {}

    def load(name, descriptor):
        if name in loaded and loaded[name] != descriptor:
            raise RuntimeError("replacing registered memory requires invalidation")
        loaded[name] = descriptor

    sender._agent.load_remote_agent.side_effect = load
    sender._agent.invalidate_remote_agent.side_effect = loaded.pop
    receiver = object.__new__(transfer.Receiver)
    receiver._shutdown = True
    receiver._sessions_lock = threading.Lock()
    receiver._registrar = Mock()
    receiver._sender_ep_instance_map = {}
    receiver._incompatible_peers = {}
    receiver._registrations = {}
    receiver._rank_info_timeout_s = 900.0 if late else 10.0
    receiver._rank_info_auth_key = sender._rank_info_auth_key
    receiver._dealers = {}
    receiver._sessions = {}
    info = SimpleNamespace(instance_name="ctx", sender_endpoints=["ctx0"])
    sender._registrar.self_rank_info = SimpleNamespace(instance_name="ctx", instance_rank=0)

    def fetch(*args):
        yield from ()
        return info

    receiver._fetch_sender_info = fetch
    frames = []
    dealer = Mock(endpoint="ctx0")
    dealer.send.side_effect = frames.append
    connect = Mock(return_value=dealer)
    monkeypatch.setattr(transfer, "ZMQMessenger", connect)

    def deliver(message):
        sender._register_peer_rank(b"route", message)
        return sender._messenger.send.call_args.args[0][1:]

    def replies(*args, **kwargs):
        if late and len(frames) == 2:
            raise TimeoutError("delayed registration")
        if len(frames) == 3:
            sender._agent.bounce_enabled = True
            sender._agent.peer_supports_bounce.return_value = True
            sender._agent.load_remote_agent.side_effect = RuntimeError("import failed")
            with pytest.raises(RuntimeError, match="import failed"):
                deliver(frames[-1])
            assert "decode11" not in sender._loaded_remote_agents
            assert "decode11" not in sender._remote_agent_descriptors
            assert sender._deferred_remote_agents["decode11"][0] == b"second"
            assert deliver(frames[0]) == [transfer.MessageType.REGISTER_RANK_INFO_RETRYABLE_ERROR]
            sender._agent.load_remote_agent.side_effect = load
        reply = deliver(frames[-1])
        if len(frames) == 1:
            assert reply == [transfer.MessageType.REGISTER_RANK_INFO_ACK]
            raise TimeoutError("lost registration reply")
        assert reply == [transfer.MessageType.REGISTER_RANK_INFO_REFRESH_ACK]
        yield "ctx0", reply

    monkeypatch.setattr(transfer, "receive_ready_replies", replies)
    params = transfer.DisaggregatedParams(ctx_info_endpoint="ctx-info")
    receiver._registrar.self_rank_info = transfer.RankInfo(
        instance_name="decode",
        instance_rank=11,
        tp_size=12,
        tp_rank=11,
        pp_size=1,
        pp_rank=0,
        layer_num_per_pp=[1],
        sender_endpoints=[],
        self_endpoint="gen",
        transfer_engine_info=b"initial",
    )
    with pytest.raises(transfer.PeerRegistrationError, match="timed out"):
        receiver._get_sender_info(params)
    assert loaded == {"decode11": b"initial"} and not receiver._sender_ep_instance_map
    assert len(frames[0]) == 2
    assert sender._publication_ttl_s == 120.0
    assert sender._retirement_ttl_s == 600.0
    assert sender._peer_timeouts == ({"decode11": 900.0} if late else {})
    sender._sleep_fenced = True
    assert deliver(frames[0]) == [transfer.MessageType.REGISTER_RANK_INFO_RETRYABLE_ERROR]
    sender._sleep_fenced = False

    # A resident context peer can serve the initial binding without supporting remaps.
    with monkeypatch.context() as patch:
        patch.setattr(receiver, "_sleep_tracker", SleepWriterTracker())
        patch.setattr(receiver, "_sender_ep_instance_map", {})
        patch.setattr(dealer.send, "side_effect", None)
        patch.setattr(transfer.logger, "warning", warning := Mock())

        def initial_ack(*args, **kwargs):
            yield sender.endpoint, deliver(dealer.send.call_args.args[0])

        patch.setattr(transfer, "receive_ready_replies", initial_ack)
        assert receiver._get_sender_info(params) is info
        assert info.shared_ucx_progress is False
        assert "ctx0" in warning.call_args.args[0]
        assert "TRTLLM_NIXL_NUM_THREADS=0" in warning.call_args.args[0]
        assert "refresh its registration" in warning.call_args.args[0]

        receiver._refresh_registrations = set()
        receiver._sender_ep_instance_map["healthy"] = SimpleNamespace(
            shared_ucx_progress=True, sender_endpoints=["healthy0"]
        )
        assert receiver.begin_rank_info(params) is None
        with receiver._sessions_lock, pytest.raises(RuntimeError, match="ctx-info"):
            receiver.require_shared_progress_locked()
        assert receiver._refresh_registrations == {"ctx-info"}
        assert receiver._sender_ep_instance_map["ctx-info"] is info

        # A replacement can keep the writer port but move its bootstrap.
        upgraded = transfer.DisaggregatedParams(ctx_info_endpoint="ctx-new") if late else params
        patch.setattr(sender, "_shared_ucx_progress", True)
        patch.setattr(sender._registrar.self_rank_info, "instance_name", "upgraded")
        original = info
        info = SimpleNamespace(instance_name="upgraded", sender_endpoints=["ctx0"])
        if late:
            attempt = receiver.begin_rank_info(upgraded)
            assert attempt is not None
            try:
                assert attempt.wait() is info
            finally:
                attempt.release()
        else:
            assert receiver._get_sender_info(upgraded) is info
        assert info.shared_ucx_progress and not receiver._refresh_registrations
        assert set(receiver._sender_ep_instance_map) == {"healthy", upgraded.ctx_info_endpoint}
        assert receiver.begin_rank_info(upgraded) is None
        with receiver._sessions_lock:
            receiver.require_shared_progress_locked()
        info = original

    for version, descriptor in enumerate((b"first", b"second"), start=1):
        receiver._kv_binding_version = version
        receiver._refresh_registrations = set(receiver._sender_ep_instance_map)
        receiver._registrar.self_rank_info.transfer_engine_info = descriptor
        if version == 2:
            with monkeypatch.context() as patch:
                patch.setattr("resource.getrlimit", lambda _: (32, 32))
                patch.setattr(receiver, "_fetch_sender_info", Mock(side_effect=AssertionError))
                with pytest.raises(transfer.PeerRegistrationError, match="file descriptors"):
                    receiver._get_sender_info(params)
                assert len(frames) == 2
                assert not receiver._incompatible_peers
        if late and version == 1:
            with pytest.raises(transfer.PeerRegistrationError, match="timed out"):
                receiver._get_sender_info(params)
        else:
            assert receiver._get_sender_info(params) is info
            assert loaded["decode11"] == descriptor

    for stale in frames[:2]:
        assert deliver(stale) == [transfer.MessageType.REGISTER_RANK_INFO_RETRYABLE_ERROR]
    assert receiver._get_sender_info(params) is info and len(frames) == 3
    assert loaded == {"decode11": b"second"}
    # Neither a plain v6 ACK nor a refresh ACK without publication fencing is sufficient.
    receiver._refresh_registrations = {"ctx-info"}
    for ack in (transfer.MessageType.REGISTER_RANK_INFO_ACK, b"REGISTER_RANK_INFO_REFRESH_ACK"):
        receiver._incompatible_peers.clear()
        monkeypatch.setattr(
            transfer, "receive_ready_replies", Mock(return_value=iter([("ctx0", [ack])]))
        )
        with pytest.raises(transfer.PeerIncompatibleError, match="versioned KV refresh"):
            receiver._get_sender_info(params)
        assert receiver._refresh_registrations == {"ctx-info"}

    receiver._sleep_tracker = SleepWriterTracker()
    receiver._incompatible_peers.clear()

    def progress_ack(*args, **kwargs):
        yield sender.endpoint, deliver(frames[-1])

    monkeypatch.setattr(transfer, "receive_ready_replies", progress_ack)
    sender._shared_ucx_progress = False
    with pytest.raises(transfer.PeerIncompatibleError, match="shared UCX progress.*ctx0"):
        receiver._get_sender_info(params)
    sender._shared_ucx_progress = True
    # A replacement can reuse both the bootstrap address and the writer port.
    local = sender._registrar.self_rank_info
    local.instance_name = "replacement"
    with pytest.raises(transfer.PeerRegistrationError, match="writer identity"):
        receiver._get_sender_info(params)
    info = SimpleNamespace(instance_name="replacement", sender_endpoints=["ctx0"])
    local.instance_rank = 1
    with pytest.raises(transfer.PeerRegistrationError, match="writer identity"):
        receiver._get_sender_info(params)
    local.instance_rank = 0
    assert receiver._get_sender_info(params) is info
    assert info.shared_ucx_progress

    receiver._refresh_registrations = {"ctx-info"}
    old_route = Mock()
    receiver._dealers["ctx0"] = old_route
    old_ack = deliver(frames[-1])
    with monkeypatch.context() as patch:
        patch.setattr(
            transfer, "receive_ready_replies", Mock(return_value=iter([("ctx0", old_ack)]))
        )
        with pytest.raises(transfer.PeerRegistrationError, match="writer identity"):
            receiver._get_sender_info(params)
        patch.setattr(transfer, "receive_ready_replies", Mock(side_effect=TimeoutError))
        with pytest.raises(transfer.PeerRegistrationError, match="timed out"):
            receiver._get_sender_info(params)
    assert receiver._dealers == {"ctx0": old_route}
    old_route.stop.assert_not_called()
    # An old port remains usable for cleanup until the last session or writer retires.
    receiver._sessions[73] = SimpleNamespace(_sender_endpoints={"ctx0"})
    tracker = receiver._sleep_tracker
    tracker.track({(74, 0): {(transfer.WriteMetaType.KV, b"token")}}, ("decode", 11), {"ctx0"})
    for endpoint in ("ctx-new", "ctx-next"):
        receiver._refresh_registrations = {"ctx-info"}
        info = SimpleNamespace(instance_name="replacement", sender_endpoints=[endpoint])
        sender._messenger.endpoint = endpoint
        assert receiver._get_sender_info(params) is info
        connect.assert_called_with(mode="DEALER", endpoint=endpoint)
        assert set(receiver._dealers) == {"ctx0"}
        receiver._dealers[endpoint] = Mock()
    if late:
        receiver.clear_session(73)
    else:
        tracker.quiesced(74, 0)
    receiver.reap_dealers(force=True)
    old_route.stop.assert_not_called()
    if late:
        tracker.quiesced(74, 0)
    else:
        receiver.clear_session(73)
    receiver._sender_ep_instance_map["shared"] = SimpleNamespace(
        instance_name="shared", sender_endpoints=["ctx0"]
    )
    receiver.reap_dealers(force=True)
    old_route.stop.assert_not_called()
    with receiver._sessions_lock:
        receiver.invalidate_sender_locked("shared", "ctx0")
    receiver.drain_rank_info_replies()
    old_route.stop.assert_called_once()
    assert set(receiver._dealers) == {"ctx-next"}
    assert not receiver.send_cancel_to_senders(73, {"ctx0"})
    assert set(receiver._dealers) == {"ctx-next"}
    sender._messenger.endpoint = "ctx0"

    sender._agent_failed = True
    worker._receiver._kv_binding_version = 2
    sender._sleep_fenced = True
    assert not worker._recover_transfer_agent(0)
    assert worker._receiver._kv_binding_version == 2
    sender._sleep_fenced = False
    assert worker._recover_transfer_agent(0)
    assert worker._receiver._kv_binding_version == 3
    sender._agent.load_remote_agent.assert_called_once_with("decode11", b"second")
    assert deliver(frames[1]) == [transfer.MessageType.REGISTER_RANK_INFO_RETRYABLE_ERROR]
    assert sender._remote_agent_descriptors == {"decode11": b"second"}


def test_refresh_fences_stale_publications_and_queued_writes(worker, task):
    sender = worker._sender
    sender._agent_failed = False
    sender._sessions_lock = threading.Lock()
    sender._sessions = {}
    sender._retired_rids = {}
    sender._pre_cancelled_rids = {}
    sender._save_peer_req_info = Mock()
    sender._send_failed_result_to_receiver = Mock()
    receiver = object.__new__(transfer.Receiver)
    receiver._shutdown = True
    receiver._sessions_lock = threading.Lock()
    receiver._registrar = SimpleNamespace(
        self_rank_info=SimpleNamespace(instance_name="decode", instance_rank=11)
    )
    receive = transfer.KVRecvTask(
        73, SimpleNamespace(block_ids_per_layer_groups=[]), 0, task._params, aux_slot=0
    )
    receive._enforce_physical_ownership = False
    token = b"report-token-123"

    def publish(version):
        receiver._kv_binding_version = version
        info = receiver._build_recv_req_info(receive)
        data = info.to_bytes()
        if not version:
            assert "kv_binding_version" not in transfer.msgpack.unpackb(data, raw=False)
        sender._respond_with_kv(b"route", [transfer.MessageType.REQUEST_DATA, data, token])
        return info

    sender._peer_kv_bindings.record("decode11", 2, b"new")
    for version in (0, 1, 3):
        info = publish(version)
        sender._save_peer_req_info.assert_not_called()
        sender._send_failed_result_to_receiver.assert_called_once_with(info, include_aux=True)
        rejected = sender._send_failed_result_to_receiver.call_args.args[0]
        assert rejected.kv_result_report_token == token
        sender._send_failed_result_to_receiver.reset_mock()
    info = publish(2)
    sender._save_peer_req_info.assert_called_once_with(info)
    sender._send_failed_result_to_receiver.assert_not_called()

    # A restart after the ACK must not admit a publication for the previous writer.
    sender._registrar.self_rank_info = SimpleNamespace(instance_name="ctx", instance_rank=0)
    receiver._get_or_connect_dealer = Mock()
    sender._messenger = Mock()
    for writer in (("old", 0), ("ctx", 1), ("ctx", 0)):
        receiver._request_sender_data("ctx0", info.to_bytes(), token, writer=writer)
        message = receiver._get_or_connect_dealer.return_value.send.call_args.args[0]
        sender._respond_with_kv(b"route", message)
        if writer != ("ctx", 0):
            rejection = transfer._make_kv_result_msg(
                writer[1],
                info.unique_rid,
                0,
                True,
                transfer.AgentResult.NOT_SUBMITTED,
                kv_result_report_token=token,
            )
            sender._messenger.send.assert_called_once_with([b"route", *rejection])
            sender._messenger.send.reset_mock()
            assert sender._save_peer_req_info.call_count == 1
    assert sender._save_peer_req_info.call_count == 2

    # A write parked before the refresh must also fail at submission.
    with pytest.raises(transfer._TransferNotSubmittedError, match="KV binding changed"):
        submit(sender, task, 0)
    sender._agent.submit_transfer_requests.assert_not_called()
    assert not sender._peer_transfer_counts


def test_reciprocal_peer_refresh_keeps_unrelated_transfers_running(worker, task, monkeypatch):
    sender, agent = worker._sender, worker._agent
    sender._agent_failed = False
    new_info = SimpleNamespace(
        instance_name="decode", instance_rank=11, transfer_engine_info=b"new"
    )
    monkeypatch.setattr(transfer.RankInfo, "from_bytes", Mock(return_value=new_info))
    original = SimpleNamespace(remote_name="decode11")
    unrelated = SimpleNamespace(remote_name="other0")
    with sender._peer_transfers((unrelated,)):
        with sender._peer_transfers((original,)):
            sender._register_peer_rank(b"", [transfer.MessageType.REGISTER_RANK_INFO, b""])
            agent.invalidate_remote_agent.assert_not_called()
            with pytest.raises(transfer._TransferNotSubmittedError):
                submit(sender, task, 0)
        agent.invalidate_remote_agent.assert_called_once_with("decode11")
        agent.load_remote_agent.assert_called_once_with("decode11", b"new")
        assert sender._peer_transfer_counts == {"other0": 1}
        assert sender._agent_generation == 0
        assert not sender._agent_failed
    sender._recover_agent.assert_not_called()


@pytest.mark.parametrize("local_bounce", [False, True])
def test_fallback_sender_refreshes_peer_after_submitted_write_drains(
    worker, task, monkeypatch, local_bounce
):
    sender, agent = worker._sender, worker._agent
    agent.bounce_enabled = local_bounce
    agent.peer_supports_bounce.return_value = False
    sender._recover_agent = None
    sender._agent_failed = False
    sender._peer_refresh_enabled = True
    new_info = SimpleNamespace(
        instance_name="decode", instance_rank=11, transfer_engine_info=b"new"
    )
    monkeypatch.setattr(transfer.RankInfo, "from_bytes", Mock(return_value=new_info))
    connections = {"decode11": b"peer"}

    def load(name, descriptor):
        assert name not in connections
        connections[name] = descriptor

    def finish_write():
        sender._register_peer_rank(b"", [transfer.MessageType.REGISTER_RANK_INFO, b""])
        assert connections == {"decode11": b"peer"}
        assert task._native_inflight == 1
        return True

    agent.load_remote_agent.side_effect = load
    agent.invalidate_remote_agent.side_effect = connections.pop
    agent.submit_transfer_requests.return_value.wait.side_effect = finish_write
    assert submit(sender, task, 0) == (True, None)
    assert connections == {"decode11": b"new"}
    assert sender._agent_generation == 0
    agent.shutdown.assert_not_called()


@pytest.mark.parametrize("local_bounce", [False, True])
@pytest.mark.parametrize(
    ("backend", "enabled"),
    [(None, True), ("", True), ("UCX", True), ("unknown", True), ("LIBFABRIC", False)],
)
def test_peer_replacement_is_enabled_only_for_ucx(
    worker, monkeypatch, backend, enabled, local_bounce
):
    if backend is None:
        monkeypatch.delenv("TRTLLM_NIXL_KVCACHE_BACKEND", raising=False)
    else:
        monkeypatch.setenv("TRTLLM_NIXL_KVCACHE_BACKEND", backend)
    monkeypatch.setattr(transfer.NixlTransferAgent, "supports_handle_retirement", True)
    monkeypatch.setattr(transfer.Sender, "_start_listener", Mock())
    monkeypatch.setattr(threading.Thread, "start", Mock())
    monkeypatch.setattr(transfer, "ZMQMessenger", Mock())
    agent = Mock(supports_handle_retirement=True, bounce_enabled=local_bounce)
    agent.peer_supports_bounce.return_value = False
    registrar = Mock(self_rank_info=SimpleNamespace(device_id=0, instance_rank=0))
    sender = transfer.Sender(registrar, agent)
    sender.shutdown = Mock()

    assert sender._peer_refresh_enabled is enabled
    assert transfer.agent_recovery_supported(False, False, 0) is enabled
    if not enabled:
        old = SimpleNamespace(instance_name="decode", instance_rank=11, transfer_engine_info=b"old")
        new = SimpleNamespace(instance_name="decode", instance_rank=11, transfer_engine_info=b"new")
        monkeypatch.setattr(transfer.RankInfo, "from_bytes", Mock(side_effect=[old, new]))
        agent.load_remote_agent.side_effect = [None, RuntimeError("handshake send failed")]
        registration = [transfer.MessageType.REGISTER_RANK_INFO, b""]
        sender._register_peer_rank(b"", registration)
        with pytest.raises(RuntimeError, match="handshake send failed"):
            sender._register_peer_rank(b"", registration)
        agent.invalidate_remote_agent.assert_not_called()
        assert not sender._deferred_remote_agents
        assert sender._agent_generation == 0


def test_recovery_releases_terminal_outbound_handles_before_inbound_drain(worker, task) -> None:
    sender, old = worker._sender, worker._agent
    outbound_retired = threading.Event()
    status = Mock(in_progress=True, release=Mock(return_value=True))

    def complete(timeout_ms):
        assert timeout_ms == 0
        status.in_progress = False

    status.wait.side_effect = complete
    task._native_inflight = 1
    sender._unreleased_statuses = [(status, task, 11, outbound_retired)]
    worker._receiver._sessions[73] = object()

    assert not worker._recover_transfer_agent(0)
    status.release.assert_called_once()
    assert outbound_retired.is_set() and task._native_inflight == 0
    assert worker._receiver._sessions
    old.shutdown.assert_not_called()

    receiver = worker._receiver
    tracker = receiver._sleep_tracker = SleepWriterTracker()
    token = b"0123456789abcdef"
    tracker.track(
        {(73, 0): {(transfer.WriteMetaType.KV, token)}}, ("gen", 0), {"ctx"}, ("ctx", ("ctx",))
    )
    receiver._sessions.clear()
    assert not transfer.Receiver.run_without_live_sessions(receiver, old.shutdown)
    assert not worker._recover_transfer_agent(0)
    old.shutdown.assert_not_called()
    tracker.acknowledge(73, 0, token)
    assert worker._recover_transfer_agent(0)
    old.shutdown.assert_called_once()


@pytest.mark.parametrize(
    "terminal,stop",
    [(TransferState.SUCCESS, False), (TransferState.FAILURE, False), (TransferState.SUCCESS, True)],
)
def test_native_wait_is_bounded_and_does_not_retire_interrupted_handles(terminal, stop):
    native = Mock()
    native.wait.side_effect = [TransferState.IN_PROGRESS, terminal]
    status = BindingsNixlTransferStatus(native)
    assert status.wait(timeout_ms=1000, stop_requested=lambda: stop) == (
        not stop and terminal == TransferState.SUCCESS
    )
    assert native.wait.call_count == (0 if stop else 2)
    assert all(0 <= call.args[0] <= 100 for call in native.wait.call_args_list)
    assert status.in_progress is stop


def test_fenced_agent_rejects_new_receive_publications(worker):
    receiver = object.__new__(transfer.Receiver)
    receiver.shutdown = Mock()
    receiver.__dict__.update(
        _sessions_lock=threading.Lock(),
        _sessions={},
        _shutdown=False,
        _recovery_sender=weakref.ref(worker._sender),
    )
    session = SimpleNamespace(_enforce_physical_ownership=False, disagg_request_id=73)
    with pytest.raises(transfer.ReceiveAdmissionFenced, match="receive admission is closed"):
        receiver.setup_session(session)
    assert not receiver._sessions


def test_unpublished_receive_failure_waits_for_peer_retirement():
    rid = 73
    node = object.__new__(KvCacheTransceiverV2)
    node.__dict__.update(
        _agent_recovery=True,
        _gen_need_sync=True,
        _gen_idle_poll_skip=False,
        _recv_sessions={},
        _local_agent_ready=lambda: True,
    )
    req = SimpleNamespace()
    node._remember_receive_start_failure(rid, req)

    def gather(local_vote):
        assert local_vote[3] == local_vote[-2] == [rid]
        # cancelled, failed, completed, retirable, verified, timed out, intents, agent ready
        peer_vote = [[], [], [], [rid] if peer_drained else [], [], [], [], [1]]
        return [local_vote, peer_vote]

    node._gen_allgather = gather
    peer_drained = False
    assert node._gen_consensus_outcome([rid], [], [rid], [], [])[1] == []
    peer_drained = True
    assert node._gen_consensus_outcome([rid], [], [rid], [], [])[1] == [rid]


@pytest.mark.parametrize("side", ["gen", "ctx"])
def test_terminal_sets_are_built_once_per_poll(side):
    class CountedIntents(set):
        unions = 0

        def __or__(self, other):
            self.unions += 1
            return super().__or__(other)

    count = 1024  # Detect repeated construction without a timing assertion.
    intents = CountedIntents({count})
    node = object.__new__(KvCacheTransceiverV2)
    node.__dict__.update(
        _agent_recovery=True,
        _gen_idle_poll_skip=False,
        _gen_need_sync=False,
        _ctx_need_tp_sync=False,
        _ctx_need_pp_sync=False,
        _recv_sessions=dict.fromkeys(range(count + 2)),
        _send_sessions=dict.fromkeys(range(count + 2)),
        _dist=SimpleNamespace(tp_allgather=None),
        _gen_allgather=None,
        _failure_intents=lambda *_: intents,
        _cancel_failed_transfers=lambda *_: None,
        _retirement_blocked=lambda session: False,
        _local_agent_ready=lambda: True,
    )

    def vote(*args, **kwargs):
        assert args[6] == list(range(count + 1))
        assert intents.unions <= 1
        # Both sides also vote timeouts and preserve failures ahead of the intents.
        return (
            ([], [], [], args[6], set(), set(), set(), {count}, True)
            if side == "gen"
            else ([], [], [], args[6], set(), set(), {count}, True)
        )

    node._consensus_outcome = vote
    getattr(node, f"_{side}_consensus_outcome")([], [0], [1], list(range(2, count)), [])


def _disconnect_status() -> Mock:
    status = Mock(in_progress=False)
    status.wait.return_value = False
    status.release.return_value = True
    status.last_status_str.return_value = "NIXL_ERR_REMOTE_DISCONNECT"
    return status


def _ok_status() -> Mock:
    return Mock(in_progress=False, wait=Mock(return_value=True), release=Mock(return_value=True))


@pytest.mark.parametrize("sibling_succeeds", [False, True])
def test_remote_disconnect_refreshes_peer_after_drain_and_single_flight_probe(
    worker, task, monkeypatch, sibling_succeeds
):
    sender, agent = worker._sender, worker._agent
    sender._agent_failed = False
    sender._loaded_remote_agents.add("other0")
    sender._remote_agent_descriptors["other0"] = b"other"
    now = [0.0]
    monkeypatch.setattr(transfer, "time", SimpleNamespace(monotonic=lambda: now[0]))
    sender._recover_agent.side_effect = worker._recover_transfer_agent

    # An unrelated peer stays active while the disconnected peer drains and backs off.
    unrelated = SimpleNamespace(remote_name="other0")
    sibling = SimpleNamespace(remote_name="decode11")
    with sender._peer_transfers((unrelated,)):
        with sender._peer_transfers((sibling,)):
            agent.submit_transfer_requests.return_value = _disconnect_status()
            assert submit(sender, task, 0) == (False, "NIXL_ERR_REMOTE_DISCONNECT")
            # Refresh waits for the in-flight sibling transfer to decode11 to drain.
            agent.invalidate_remote_agent.assert_not_called()
            agent.load_remote_agent.assert_not_called()
            assert "decode11" in sender._deferred_remote_agents
            with pytest.raises(transfer._TransferNotSubmittedError):
                submit(sender, task, 0)
            if sibling_succeeds:
                sender._clear_peer_disconnect_failures_locked({"decode11"}, 0)
                assert sender._peer_disconnect_failures == {"decode11": 1}
            else:
                sender._handle_peer_disconnect_locked("decode11", 0)
                assert sender._peer_disconnect_failures == {"decode11": 1}
        # Queued requests during the initial 1s backoff fail fast without probing.
        agent.invalidate_remote_agent.assert_not_called()
        with pytest.raises(transfer._TransferNotSubmittedError):
            submit(sender, task, 0)
        assert sender._peer_transfer_counts == {"other0": 1}
        assert not sender._agent_failed
        assert sender._agent_generation == 0
        agent.shutdown.assert_not_called()

    # After backoff elapses, one probe refreshes decode11 while concurrent writes fail fast.
    now[0] += transfer._PEER_DISCONNECT_BACKOFF_INITIAL_S
    probe_checked = [False]

    def probe_wait(*_args, **_kwargs):
        assert "decode11" in sender._peer_probing
        with pytest.raises(transfer._TransferNotSubmittedError, match="probing"):
            submit(sender, task, 0)
        # Healthy peers continue submitting while decode11 is probing.
        assert submit(sender, task, 0, "other0") == (True, None)
        probe_checked[0] = True
        return True

    def submit_side_effect(req):
        if req.remote_name == "other0":
            return _ok_status()
        status = Mock(in_progress=False, release=Mock(return_value=True))
        status.wait.side_effect = probe_wait
        return status

    agent.submit_transfer_requests.side_effect = submit_side_effect
    assert submit(sender, task, 0) == (True, None)
    assert probe_checked[0]
    agent.invalidate_remote_agent.assert_called_once_with("decode11")
    agent.load_remote_agent.assert_called_once_with("decode11", b"peer")
    assert not sender._deferred_remote_agents
    assert not sender._peer_probing
    assert not sender._peer_disconnect_failures
    assert sender._agent_generation == 0
    agent.shutdown.assert_not_called()


def test_repeated_remote_disconnect_uses_capped_exponential_backoff_without_rebuilding_agent(
    worker, task, monkeypatch
):
    sender, old = worker._sender, worker._agent
    sender._agent_failed = False
    sender._loaded_remote_agents.add("other0")
    sender._remote_agent_descriptors["other0"] = b"other"
    now = [0.0]
    monkeypatch.setattr(transfer, "time", SimpleNamespace(monotonic=lambda: now[0]))
    sender._recover_agent.side_effect = worker._recover_transfer_agent

    old.submit_transfer_requests.side_effect = lambda req: (
        _ok_status() if req.remote_name == "other0" else _disconnect_status()
    )

    expected_backoffs = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 60.0, 60.0]
    for idx, expected_backoff in enumerate(expected_backoffs, start=1):
        assert submit(sender, task, 0) == (False, "NIXL_ERR_REMOTE_DISCONNECT")
        assert sender._peer_disconnect_failures == {"decode11": idx}
        assert not sender._peer_probing
        assert sender._agent_generation == 0
        assert not sender._agent_failed
        old.shutdown.assert_not_called()

        # Just before backoff expires, decode11 still fails fast while other0 stays healthy.
        now[0] += expected_backoff - 0.1
        with pytest.raises(transfer._TransferNotSubmittedError):
            submit(sender, task, 0)
        assert submit(sender, task, 0, "other0") == (True, None)

        # Once backoff expires, the next request refreshes and probes decode11.
        now[0] += 0.2

    assert old.invalidate_remote_agent.call_count == len(expected_backoffs) - 1
    assert old.load_remote_agent.call_count == len(expected_backoffs) - 1
    assert sender._agent_generation == 0
    old.shutdown.assert_not_called()

    # A new descriptor from the peer resets backoff and reloads immediately.
    fresh = SimpleNamespace(instance_name="decode", instance_rank=11, transfer_engine_info=b"fresh")
    monkeypatch.setattr(transfer.RankInfo, "from_bytes", Mock(return_value=fresh))
    sender._register_peer_rank(b"", [transfer.MessageType.REGISTER_RANK_INFO, b""])
    assert not sender._peer_disconnect_failures
    assert not sender._deferred_remote_agents
    old.load_remote_agent.assert_called_with("decode11", b"fresh")


def test_grouped_partial_success_clears_completed_peer_and_refreshes_disconnected_peer(
    worker, task, monkeypatch
):
    sender, agent = worker._sender, worker._agent
    sender._agent_failed = False
    sender._loaded_remote_agents.add("other0")
    sender._remote_agent_descriptors["other0"] = b"other"
    sender._peer_disconnect_failures = {"other0": 2}
    now = [0.0]
    monkeypatch.setattr(transfer, "time", SimpleNamespace(monotonic=lambda: now[0]))
    sender._recover_agent.side_effect = worker._recover_transfer_agent

    agent.submit_transfer_requests.side_effect = lambda req: (
        _ok_status() if req.remote_name == "other0" else _disconnect_status()
    )
    group = transfer._TransferRequestGroup(
        (
            SimpleNamespace(op=transfer.TransferOp.WRITE, remote_name="other0", dst_descs=object()),
            SimpleNamespace(
                op=transfer.TransferOp.WRITE, remote_name="decode11", dst_descs=object()
            ),
        )
    )
    assert sender._submit_transfer(task, 11, group, agent_generation=0) == (
        False,
        "NIXL_ERR_REMOTE_DISCONNECT",
    )
    assert "other0" not in sender._peer_disconnect_failures
    assert sender._peer_disconnect_failures == {"decode11": 1}
    assert sender._deferred_remote_agents["decode11"] == (
        b"peer",
        transfer._PEER_DISCONNECT_BACKOFF_INITIAL_S,
    )
    assert sender._agent_generation == 0


def test_same_peer_grouped_partial_success_advances_disconnect_backoff(worker, task, monkeypatch):
    sender, old = worker._sender, worker._agent
    sender._agent_failed = False
    sender._peer_disconnect_failures = {"decode11": 2}
    now = [0.0]
    monkeypatch.setattr(transfer, "time", SimpleNamespace(monotonic=lambda: now[0]))
    sender._recover_agent.side_effect = worker._recover_transfer_agent

    old.submit_transfer_requests.side_effect = [_ok_status(), _disconnect_status()]
    group = transfer._TransferRequestGroup(
        (
            SimpleNamespace(
                op=transfer.TransferOp.WRITE, remote_name="decode11", dst_descs=object()
            ),
            SimpleNamespace(
                op=transfer.TransferOp.WRITE, remote_name="decode11", dst_descs=object()
            ),
        )
    )
    assert sender._submit_transfer(task, 11, group, agent_generation=0) == (
        False,
        "NIXL_ERR_REMOTE_DISCONNECT",
    )
    # Member 0's success must not clear decode11's prior count before member 1 disconnects.
    assert sender._peer_disconnect_failures == {"decode11": 3}
    assert sender._deferred_remote_agents["decode11"] == (b"peer", 4.0)
    assert sender._agent_generation == 0
    old.shutdown.assert_not_called()


def test_stale_generation_finalizer_does_not_mutate_rebuilt_peer_state(worker, task):
    sender = worker._sender
    sender._agent_failed = False
    sender._agent_generation = 1
    sender._peer_disconnect_failures = {"decode11": 2}
    # A sibling that completed on generation 0 finalizes after generation 1 is installed.
    with sender._loaded_remote_agents_lock:
        sender._clear_peer_disconnect_failures_locked({"decode11"}, 0)
        assert sender._peer_disconnect_failures == {"decode11": 2}
        sender._handle_peer_disconnect_locked("decode11", 0)
        assert sender._peer_disconnect_failures == {"decode11": 2}
        assert "decode11" not in sender._deferred_remote_agents


def test_instance_probe_lease_wait_scaled_hold_and_rebuild_preservation(worker, task, monkeypatch):
    sender, old = worker._sender, worker._agent
    sender._agent_failed = False
    now = [0.0]
    monkeypatch.setattr(transfer, "time", SimpleNamespace(monotonic=lambda: now[0]))

    def register(instance_name: str, rank: int, descriptor: bytes) -> None:
        info = SimpleNamespace(
            instance_name=instance_name, instance_rank=rank, transfer_engine_info=descriptor
        )
        monkeypatch.setattr(transfer.RankInfo, "from_bytes", Mock(return_value=info))
        sender._register_peer_rank(b"", [transfer.MessageType.REGISTER_RANK_INFO, b""])

    register("decode", 0, b"d0")
    register("decode", 1, b"d1")
    register("decode", 2, b"d2")
    register("other", 0, b"o0")
    old.load_remote_agent.reset_mock()
    old.invalidate_remote_agent.reset_mock()

    def slow_disconnect_status(delay_s: float = 30.0) -> Mock:
        status = Mock(in_progress=False, release=Mock(return_value=True))
        status.last_status_str.return_value = "NIXL_ERR_REMOTE_DISCONNECT"

        def wait(*_args, **_kwargs) -> bool:
            now[0] += delay_s
            return False

        status.wait.side_effect = wait
        return status

    old.submit_transfer_requests.side_effect = lambda req: (
        _ok_status() if req.remote_name in ("decode2", "other0") else slow_disconnect_status(30.0)
    )

    # First failure on decode0 (30s): schedules 1s backoff without activating the 9x hold yet.
    assert submit(sender, task, 0, "decode0") == (False, "NIXL_ERR_REMOTE_DISCONNECT")
    assert now[0] == 30.0
    assert sender._peer_disconnect_failures == {"decode0": 1}
    assert not getattr(sender, "_instance_probe_hold_until", {})

    # Second failure on decode1 (30s): holds the whole "decode" instance for 9 * 30s = 270s.
    assert submit(sender, task, 0, "decode1") == (False, "NIXL_ERR_REMOTE_DISCONNECT")
    assert now[0] == 60.0
    assert sender._peer_disconnect_failures == {"decode0": 1, "decode1": 1}
    assert sender._instance_probe_hold_until["decode"] == 330.0

    # Neither decode0 nor decode1 probes during the 270s hold.
    now[0] = 100.0
    for peer in ("decode0", "decode1"):
        with pytest.raises(transfer._TransferNotSubmittedError):
            submit(sender, task, 0, peer)
    old.load_remote_agent.assert_not_called()

    # A normal write to a healthy sibling rank (decode2) succeeds without lifting the hold.
    assert submit(sender, task, 0, "decode2") == (True, None)
    assert sender._instance_probe_hold_until["decode"] == 330.0
    for peer in ("decode0", "decode1"):
        with pytest.raises(transfer._TransferNotSubmittedError):
            submit(sender, task, 0, peer)

    # An unrelated local-agent rebuild preserves disconnect counts, deferrals, and the hold.
    sender._agent_failed = True
    assert worker._recover_transfer_agent(0)
    replacement = worker._agent
    assert replacement is not old
    assert sender._agent_generation == 1
    replayed_names = {c.args[0] for c in replacement.load_remote_agent.call_args_list}
    assert "decode0" not in replayed_names
    assert "decode1" not in replayed_names
    assert {"decode2", "other0"} <= replayed_names
    assert "decode0" not in sender._loaded_remote_agents
    assert "decode1" not in sender._loaded_remote_agents
    assert "decode0" in sender._deferred_remote_agents
    assert "decode1" in sender._deferred_remote_agents
    assert sender._peer_disconnect_failures == {"decode0": 1, "decode1": 1}
    assert sender._instance_probe_hold_until["decode"] == 330.0
    replacement.load_remote_agent.reset_mock()

    # Still held just before 330s (270s after the 60s failure).
    now[0] = 329.9
    for peer in ("decode0", "decode1"):
        with pytest.raises(transfer._TransferNotSubmittedError):
            submit(sender, task, 1, peer)
    replacement.load_remote_agent.assert_not_called()

    # At 330s, decode0 probes; while decode0 holds the instance lease, decode1 is refused
    # before reload while unrelated instance other0 continues normally.
    now[0] = 330.0
    checked_single_flight = [False]

    def probe_wait(*_args, **_kwargs) -> bool:
        assert "decode" in sender._instance_probing
        with pytest.raises(transfer._TransferNotSubmittedError, match="probing"):
            submit(sender, task, 1, "decode1")
        assert replacement.load_remote_agent.call_args_list == [call("decode0", b"d0")]
        assert submit(sender, task, 1, "decode2") == (True, None)
        assert submit(sender, task, 1, "other0") == (True, None)
        checked_single_flight[0] = True
        return True

    def replacement_submit(req):
        if req.remote_name == "decode0":
            status = Mock(in_progress=False, release=Mock(return_value=True))
            status.wait.side_effect = probe_wait
            return status
        return _ok_status()

    replacement.submit_transfer_requests.side_effect = replacement_submit
    assert submit(sender, task, 1, "decode0") == (True, None)
    assert checked_single_flight[0]
    assert "decode" not in sender._instance_probe_hold_until
    assert "decode" not in sender._instance_disconnect_failures
    assert "decode0" not in sender._peer_disconnect_failures

    # Lifting the hold lets decode1 probe and recover immediately.
    assert submit(sender, task, 1, "decode1") == (True, None)
    assert not sender._peer_disconnect_failures
    assert not sender._deferred_remote_agents


def test_disconnect_reload_failures_stay_peer_local_until_peer_is_heard_from(
    worker, task, monkeypatch
):
    sender, agent = worker._sender, worker._agent
    sender._agent_failed = False
    sender._sessions_lock = threading.Lock()
    sender._sessions = {}
    sender._pre_cancelled_rids = {}
    sender._retired_rids = {}
    sender._peer_requests = {}
    sender._peer_requests_timestamps = {}
    sender._peer_requests_lock = threading.Lock()
    sender._registrar.get_peer_overlap.return_value = SimpleNamespace(ranks=[0])
    now = [0.0]
    monkeypatch.setattr(transfer, "time", SimpleNamespace(monotonic=lambda: now[0]))

    # Peer was already heard from during registration before the disconnect.
    sender._note_peer_heard("decode11")
    agent.submit_transfer_requests.return_value = _disconnect_status()
    assert submit(sender, task, 0) == (False, "NIXL_ERR_REMOTE_DISCONNECT")
    assert sender._deferred_remote_agents["decode11"] == (b"peer", 1.0)

    agent.load_remote_agent.side_effect = RuntimeError("Connection refused")
    expected_delays = [2.0, 4.0, 8.0, 16.0, 32.0]
    next_retry = 1.0
    for expected_delay in expected_delays:
        now[0] = next_retry
        with pytest.raises(transfer._TransferNotSubmittedError):
            submit(sender, task, 0)
        sender._recover_agent.assert_not_called()
        assert not sender._agent_failed
        next_retry = now[0] + expected_delay
        assert sender._deferred_remote_agents["decode11"] == (b"peer", next_retry)
        now[0] = next_retry - 0.1
        calls_before = agent.load_remote_agent.call_count
        with pytest.raises(transfer._TransferNotSubmittedError):
            submit(sender, task, 0)
        assert agent.load_remote_agent.call_count == calls_before

    # Deliver a REQUEST_DATA before each counted reload, with one unheard reload in between:
    # heard-fail (1), unheard-fail (stays peer-local without resetting load count),
    # heard-fail (2), heard-fail (3 -> rebuild).
    req_info = SimpleNamespace(
        sender_req_id=99,
        instance_name="decode",
        instance_rank=11,
        unique_rid=99,
        context_first=False,
        wants_no_submission_result=False,
        kv_binding_version=0,
        slice_id=None,
    )
    monkeypatch.setattr(transfer.RecvReqInfo, "from_bytes", Mock(return_value=req_info))
    monkeypatch.setattr(transfer, "_check_kv_result_report_token", Mock(return_value=b"tok"))

    def deliver_request_data() -> None:
        sender._respond_with_kv(b"", [transfer.MessageType.REQUEST_DATA, b"", b"tok"])

    # 1st heard-fail
    deliver_request_data()
    now[0] = next_retry
    with pytest.raises(transfer._TransferNotSubmittedError):
        submit(sender, task, 0)
    sender._recover_agent.assert_not_called()
    assert not sender._agent_failed
    assert sender._peer_load_failures["decode11"] == 1

    # Unheard fail: stays peer-local and preserves _peer_load_failures == 1
    now[0] = sender._deferred_remote_agents["decode11"][1]
    with pytest.raises(transfer._TransferNotSubmittedError):
        submit(sender, task, 0)
    sender._recover_agent.assert_not_called()
    assert not sender._agent_failed
    assert sender._peer_load_failures["decode11"] == 1

    # 2nd heard-fail
    deliver_request_data()
    now[0] = sender._deferred_remote_agents["decode11"][1]
    with pytest.raises(transfer._TransferNotSubmittedError):
        submit(sender, task, 0)
    sender._recover_agent.assert_not_called()
    assert not sender._agent_failed
    assert sender._peer_load_failures["decode11"] == 2

    # 3rd heard-fail escalates to the existing #22530 local-agent rebuild.
    deliver_request_data()
    now[0] = sender._deferred_remote_agents["decode11"][1]
    with pytest.raises(transfer._TransferNotSubmittedError):
        submit(sender, task, 0)
    assert sender._agent_failed
    sender._recover_agent.assert_called_once_with(0)


def test_single_late_heard_message_after_disconnect_does_not_trigger_rebuild(
    worker, task, monkeypatch
):
    sender, agent = worker._sender, worker._agent
    sender._agent_failed = False
    sender._recover_agent = Mock()
    now = [0.0]
    monkeypatch.setattr(transfer, "time", SimpleNamespace(monotonic=lambda: now[0]))

    sender._note_peer_heard("decode11")
    agent.submit_transfer_requests.return_value = _disconnect_status()
    assert submit(sender, task, 0) == (False, "NIXL_ERR_REMOTE_DISCONNECT")

    # One late message arrives right after disconnect (e.g. just before SIGKILL), then silence.
    sender._note_peer_heard("decode11")
    agent.load_remote_agent.side_effect = RuntimeError("Connection refused")
    for _ in range(5):
        now[0] = sender._deferred_remote_agents["decode11"][1]
        with pytest.raises(transfer._TransferNotSubmittedError):
            submit(sender, task, 0)
        sender._recover_agent.assert_not_called()
        assert not sender._agent_failed


def test_timed_out_probe_defers_peer_and_applies_backoff_and_hold(worker, task, monkeypatch):
    sender, old = worker._sender, worker._agent
    sender._agent_failed = False
    sender._retirement_timeout_s = 30.0
    sender._peer_instance_names = {"decode11": "decode", "other0": "other"}
    sender._loaded_remote_agents.add("other0")
    sender._remote_agent_descriptors["other0"] = b"other"
    now = [0.0]
    monkeypatch.setattr(transfer, "time", SimpleNamespace(monotonic=lambda: now[0]))
    sender._recover_agent.side_effect = worker._recover_transfer_agent

    # Initial released disconnect schedules a 1s backoff (attempt=1, instance_attempt=1).
    old.submit_transfer_requests.return_value = _disconnect_status()
    assert submit(sender, task, 0) == (False, "NIXL_ERR_REMOTE_DISCONNECT")
    assert sender._peer_disconnect_failures == {"decode11": 1}

    # At t=1.0, the probe times out (in_progress=True, unretired), triggering a rebuild.
    now[0] = 1.0

    def slow_timeout_wait(*_args, **_kwargs) -> bool:
        now[0] += sender._retirement_timeout_s
        return False

    timeout_status = Mock(in_progress=True)
    timeout_status.wait.side_effect = slow_timeout_wait
    timeout_status.last_status_str.return_value = "NIXL_IN_PROG"
    old.submit_transfer_requests.return_value = timeout_status

    def recover_after_drain(gen: int) -> bool:
        timeout_status.in_progress = False
        return worker._recover_transfer_agent(gen)

    sender._recover_agent.side_effect = recover_after_drain

    assert submit(sender, task, 0) == (False, "NIXL request awaits agent teardown")
    replacement = worker._agent
    assert replacement is not old
    assert sender._agent_generation == 1
    assert not sender._agent_failed
    # decode11 stays deferred across the rebuild with backoff and 9x timeout hold applied.
    replayed_names = {c.args[0] for c in replacement.load_remote_agent.call_args_list}
    assert "decode11" not in replayed_names
    assert "other0" in replayed_names
    assert "decode11" in sender._deferred_remote_agents
    assert sender._peer_disconnect_failures == {"decode11": 2}
    assert sender._instance_probe_hold_until["decode"] == 31.0 + 9.0 * 30.0
    replacement.load_remote_agent.reset_mock()

    # Writes before the 9x hold expires fail fast without reloading or rebuilding again.
    now[0] = 300.9
    with pytest.raises(transfer._TransferNotSubmittedError):
        submit(sender, task, 1)
    replacement.load_remote_agent.assert_not_called()
    assert sender._agent_generation == 1

    # Once the hold expires, a successful probe clears the hold and failure count.
    now[0] = 301.0
    replacement.submit_transfer_requests.return_value = _ok_status()
    assert submit(sender, task, 1) == (True, None)
    assert not sender._peer_disconnect_failures
    assert "decode" not in sender._instance_probe_hold_until


@pytest.mark.parametrize(
    ("wait_s", "drain_succeeded", "expect_replayed"),
    [
        (0.2, True, True),
        (0.2, False, False),
        (29.95, True, False),
    ],
)
def test_fenced_probe_during_rebuild_handles_drain_outcome(
    worker, task, monkeypatch, wait_s, drain_succeeded, expect_replayed
):
    sender, old = worker._sender, worker._agent
    sender._agent_failed = False
    sender._retirement_timeout_s = 30.0
    sender._peer_instance_names = {"decode11": "decode", "other0": "other"}
    sender._loaded_remote_agents.add("other0")
    sender._remote_agent_descriptors["other0"] = b"other"
    now = [0.0]
    monkeypatch.setattr(transfer, "time", SimpleNamespace(monotonic=lambda: now[0]))
    sender._recover_agent.side_effect = worker._recover_transfer_agent

    # Initial released disconnect schedules a 1s backoff (attempt=1, instance_attempt=1).
    old.submit_transfer_requests.return_value = _disconnect_status()
    assert submit(sender, task, 0) == (False, "NIXL_ERR_REMOTE_DISCONNECT")

    # At t=1.0, another thread fences _agent_failed while the probe is waiting; during
    # rebuild drain, wait(timeout_ms=0) reports drain_succeeded for the fenced probe handle.
    now[0] = 1.0
    fenced_status = Mock(in_progress=True)
    fenced_status.release.return_value = True

    def fenced_wait(timeout_ms=0, **_kwargs) -> bool:
        if timeout_ms > 0:
            now[0] += wait_s
            sender._agent_failed = True
            return False
        fenced_status.in_progress = False
        return drain_succeeded

    fenced_status.wait.side_effect = fenced_wait
    fenced_status.last_status_str.return_value = "NIXL_IN_PROG"
    old.submit_transfer_requests.return_value = fenced_status

    assert submit(sender, task, 0) == (False, "NIXL request awaits agent teardown")
    replacement = worker._agent
    assert replacement is not old
    assert sender._agent_generation == 1
    assert not sender._agent_failed
    replayed_names = {c.args[0] for c in replacement.load_remote_agent.call_args_list}
    assert not getattr(sender, "_fenced_probe_statuses", {})

    if expect_replayed:
        assert "decode11" in replayed_names
        assert "decode11" not in sender._deferred_remote_agents
        assert "decode11" not in sender._peer_disconnect_failures
        assert "decode" not in sender._instance_probe_hold_until
        # Immediate writes to decode11 succeed on generation 1 without any 9x hold.
        replacement.submit_transfer_requests.return_value = _ok_status()
        assert submit(sender, task, 1) == (True, None)
    else:
        assert "decode11" not in replayed_names
        assert sender._instance_probe_hold_until["decode"] == pytest.approx(
            1.0 + wait_s + 9 * wait_s
        )
        assert sender._deferred_remote_agents["decode11"] == (
            b"peer",
            pytest.approx(1.0 + wait_s + 2.0),
        )


def test_rebuild_replay_clears_peer_load_failures(worker, task, monkeypatch):
    sender, old = worker._sender, worker._agent
    sender._agent_failed = True
    sender._peer_load_failures = {"decode11": 2}
    sender._deferred_remote_agents["decode11"] = (b"peer", 0.0)
    now = [0.0]
    monkeypatch.setattr(transfer, "time", SimpleNamespace(monotonic=lambda: now[0]))

    assert worker._recover_transfer_agent(0)
    replacement = worker._agent
    assert replacement is not old
    assert "decode11" not in sender._peer_load_failures

    # After a later disconnect and one late heard message, a single failed reload must not
    # escalate to a local-agent rebuild.
    sender._recover_agent = Mock()
    replacement.submit_transfer_requests.return_value = _disconnect_status()
    assert submit(sender, task, 1) == (False, "NIXL_ERR_REMOTE_DISCONNECT")
    sender._note_peer_heard("decode11")
    replacement.load_remote_agent.side_effect = RuntimeError("Connection refused")
    now[0] = sender._deferred_remote_agents["decode11"][1]
    with pytest.raises(transfer._TransferNotSubmittedError):
        submit(sender, task, 1)
    assert sender._peer_load_failures == {"decode11": 1}
    assert not sender._agent_failed
    sender._recover_agent.assert_not_called()


def test_receive_budget_is_scoped_to_the_publication(monkeypatch: pytest.MonkeyPatch) -> None:
    _, sender, _ = _make_sleep_worker(dp_size=2, peer_requests={})
    now = 0.0
    monkeypatch.setattr(transfer, "time", SimpleNamespace(monotonic=lambda: now))
    sender._peer_timeouts["gen0"] = 900.0
    sender._registrar.get_peer_overlap = lambda *_: SimpleNamespace(ranks=[0])
    sender._registrar.get_peer_rank_info = lambda *_: SimpleNamespace(
        dp_rank=0, self_endpoint="gen"
    )
    for rid, rank in [(901, 0), (902, 1)]:
        info = _make_recv_req_info(
            rid, bytes(16), instance_rank=rank, wants_no_submission_result=True
        )
        sender._respond_with_kv(b"peer", [b"REQUEST_DATA", info.to_bytes(), bytes(16)])
    sender._peer_timeouts.clear()
    now = 121.0
    sender.sweep_stale_req_infos()
    assert set(sender._peer_requests) == {901}
    now = 901.0
    sender.sweep_stale_req_infos()
    assert not sender._peer_requests
    now = 1502.0
    sender.sweep_stale_req_infos()
    assert set(sender._expired_publication_fences) == {901}
    assert {key[0] for key in sender._expired_bounce_requests} == {901}
    now = 1801.0
    sender.sweep_stale_req_infos()
    assert not sender._expired_bounce_requests
    assert not sender._expired_publication_fences
    assert not sender._extended_deadlines


def test_prepare_sleep_retires_unused_adp_peer_publications_and_sweeps_without_sessions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np

    token = b"0123456789abcdef"
    info = transfer.RecvReqInfo(
        sender_req_id=501,
        instance_name="gen",
        instance_rank=0,
        block_ids_per_layer_groups=[np.array([0], dtype=np.int64)],
        unique_rid=501,
        slice_id=0,
        context_first=False,
        wants_no_submission_result=False,
        kv_result_report_token=token,
    )
    sender = object.__new__(transfer.Sender)
    sender.__dict__.update(
        _loaded_remote_agents_lock=threading.Lock(),
        _sessions_lock=threading.Lock(),
        _peer_requests_lock=threading.Lock(),
        _shutdown_requested=False,
        _agent_failed=False,
        _ownership_poisoned=None,
        _enforce_physical_ownership=False,
        _context_first_ownership=False,
        _sessions={},
        _peer_requests={501: {0: info}},
        _peer_requests_timestamps={501: 0.0},
        _pre_cancelled_rids={},
        _routed_cancels={},
        _expired_publication_fences={},
        _pending_session_quiescence=set(),
        _retired_rids=set(),
        _sleep_fenced=False,
        _send_task_queues=[],
        _pending_settlements=[],
        _unreleased_statuses=[],
    )
    sent_no_sub = []
    sender._send_no_submission = lambda req_info, *, terminal=True: sent_no_sub.append(
        (req_info.unique_rid, req_info.kv_result_report_token, terminal)
    )
    tw = object.__new__(transfer.TransferWorker)
    tw.__dict__.update(
        _sender=sender,
        _receiver=SimpleNamespace(
            _sessions_lock=threading.Lock(),
            _sessions={},
            _shutdown_requested=False,
            _ownership_poisoned=None,
            _sleep_tracker=SleepWriterTracker(),
            reap_dealers=Mock(),
            require_shared_progress_locked=Mock(),
            _sender_ep_instance_map={},
            _fabric_export_lock=threading.Lock(),
            _registrar=SimpleNamespace(self_rank_info=SimpleNamespace(fabric_export=None)),
        ),
        _retirement_watchdog=None,
        _worker_threads=[],
    )

    tw.prepare_sleep()
    tw.stop_for_sleep()

    assert sender._sleep_fenced is True
    assert sender._peer_requests == {}
    assert 501 in sender._pre_cancelled_rids
    assert 501 in sender._expired_publication_fences
    # An unselected ADP candidate must neither fail the request nor send
    # an extended result to a v6 receiver that did not request one.
    assert not sent_no_sub

    # check_context_transfer_status sweeps stale peer_requests even when this rank
    # never created a send session (e.g., unused ADP rank with tp=1, pp=1).
    tx = object.__new__(KvCacheTransceiverV2)
    tx._ever_had_send_session = False
    tx._ctx_need_tp_sync = False
    tx._ctx_need_pp_sync = False
    tx._mapping = SimpleNamespace(pp_size=1)
    tx._transfer_worker = tw
    tw.prefilling_rids = tx._prefilling_rids
    now = [100.0]
    monkeypatch.setattr(transfer.time, "monotonic", lambda: now[0])
    sender._retired_rids = {}
    sender._routed_cancels.clear()
    sender._expired_publication_fences.clear()
    sender._expired_bounce_requests = {}
    sweep = Mock(wraps=sender.sweep_stale_req_infos)
    sender.sweep_stale_req_infos = sweep
    tx.check_context_transfer_status(at_least_request_num=0)
    sweep.assert_not_called()

    sender._add_req_info(501, 0, info)
    tx._wait_reqs = {}
    tx._send_sessions = {}
    tw.has_all_peer_req_infos_for_send = Mock(return_value=True)

    def context_request(rid: int) -> LlmRequest:
        sender._add_req_info(rid, 0, info)
        req = LlmRequest(
            request_id=rid,
            input_tokens=[1, 2],
            max_new_tokens=1,
            sampling_config=SamplingConfig(1),
            is_streaming=False,
            llm_request_type=LlmRequestType.LLMREQUEST_TYPE_CONTEXT_ONLY,
        )
        req.py_disaggregated_params = transfer.DisaggregatedParams(
            disagg_request_id=rid, schedule_style=transfer.DisaggScheduleStyle.GENERATION_FIRST
        )
        return req

    from tensorrt_llm._torch.pyexecutor.executor_request_queue import RequestQueueItem
    from tensorrt_llm._torch.pyexecutor.scheduler.waiting_queue import FCFSWaitingQueue

    # GEN can publish before the orchestrator has even delivered the CTX request.
    sender._publication_timeout_s = 300.0
    incoming = context_request(504)
    request, cancelled = context_request(502), context_request(503)
    sender._add_req_info(502, 1, info)
    now[0] += 122.0
    tx.check_context_transfer_status(at_least_request_num=0)
    assert set(sender._peer_requests) == {501, 502, 503, 504}
    now[0] += 1.0
    with monkeypatch.context() as patch:
        patch.setattr(
            tw, "has_all_peer_req_infos_for_send", lambda rid: sender._is_req_ready(rid, 1)
        )
        tx.prepare_context_requests([incoming])
    assert incoming.state.name == "CONTEXT_INIT"
    tx._prefilling_rids.remove(504)
    sender._remove_req_info(504)
    waiting = FCFSWaitingQueue([RequestQueueItem(502), RequestQueueItem(503)])
    tx.set_queued_request_lookup(waiting.queued_load.__contains__)
    now[0] += 180.0
    tx.check_context_transfer_status(at_least_request_num=0)
    assert set(sender._peer_requests) == {502, 503}
    assert set(sender._peer_requests[502]) == {0, 1}
    assert waiting.pop_request().id == 502
    assert waiting.pop_request().id == 503
    sweep.reset_mock()
    sender._publication_timeout_s = 60.0
    tw.has_all_peer_req_infos_for_send.return_value = False
    tx.prepare_context_requests([request, cancelled])
    now[0] += sender._STALE_REQ_INFO_TTL_S + 1.0
    tx.check_context_transfer_status(at_least_request_num=0)
    assert set(sender._peer_requests) == {502, 503}
    assert set(tx._wait_reqs) == {502, 503}
    tw.has_all_peer_req_infos_for_send.return_value = True
    tx.prepare_context_requests([])
    sender._add_req_info(501, 0, info)
    assert tx._prefilling_rids == {502, 503}
    cancelled.context_chunk_size = 1
    cancelled.move_to_next_context_chunk()
    cancelled.finish_by_reason(FinishReason.CANCELLED)
    PyExecutor._do_terminate_request(Mock(kv_cache_transceiver=tx), cancelled)
    assert tx._prefilling_rids == {502}
    tx.check_context_transfer_status(at_least_request_num=0)
    tx.check_context_transfer_status(at_least_request_num=0)
    sweep.assert_called_once()
    assert 501 in sender._peer_requests
    now[0] += sender._STALE_REQ_INFO_TTL_S + 1.0
    tx.check_context_transfer_status(at_least_request_num=0)
    assert set(sender._peer_requests) == {502}
    assert sweep.call_count == 2
    tw.create_tx_session = Mock()
    tx._get_or_create_send_session(request)
    assert not tx._prefilling_rids
    now[0] += 2.0
    tw.sweep_stale_req_infos()
    assert not sender._peer_requests


@pytest.mark.parametrize("initial_cancel_queued", [False, True])
def test_sleep_fenced_direct_refusal_uses_v6_failure_and_waits_for_drain(
    initial_cancel_queued: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np

    token = b"fedcba9876543210"
    info = transfer.RecvReqInfo(
        sender_req_id=601,
        instance_name="gen",
        instance_rank=0,
        block_ids_per_layer_groups=[np.array([0], dtype=np.int64)],
        unique_rid=601,
        slice_id=0,
        context_first=False,
        wants_no_submission_result=False,
        kv_result_report_token=token,
    )
    sender = object.__new__(transfer.Sender)
    sender.__dict__.update(
        _sessions_lock=threading.Lock(),
        _peer_requests_lock=threading.Lock(),
        _enforce_physical_ownership=False,
        _context_first_ownership=False,
        _sessions={},
        _peer_requests={},
        _retired_rids=set(),
        _pre_cancelled_rids={},
        _expired_publication_fences={},
        _sleep_fenced=True,
        _registrar=SimpleNamespace(
            self_rank_info=SimpleNamespace(instance_name="ctx", instance_rank=0)
        ),
    )
    sender._instance_rank = 0
    sender._get_result_receiver_endpoint = Mock(return_value="gen")
    sender._route_result_messages_to_receiver = Mock()
    sender._respond_with_kv(b"peer", [b"REQUEST_DATA", info.to_bytes(), token])
    sender._route_result_messages_to_receiver.assert_called_once()
    assert sender._route_result_messages_to_receiver.call_args.args[2] == [
        transfer._make_kv_result_msg(
            0, 601, 0, True, transfer.AgentResult.FAILED, kv_result_report_token=token
        )
    ]

    sender._route_result_messages_to_receiver.reset_mock()
    sender._respond_with_kv(
        b"peer", [b"REQUEST_DATA", info.to_bytes(), token, transfer.msgpack.packb(("ctx", 0))]
    )
    assert sender._route_result_messages_to_receiver.call_args.args[2] == [
        sender._no_submission_msg(601, 0, token)
    ]

    def _make_rx(
        result_status: transfer.AgentResult,
        *,
        silent_candidate: bool = False,
        enable_kv_sleep: bool = True,
        cancel_before_close: bool = False,
    ) -> transfer.RxSession:
        task = transfer.KVRecvTask(
            unique_rid=601,
            chunk=SimpleNamespace(),
            slice_id=0,
            params=transfer.DisaggregatedParams(disagg_request_id=601),
            aux_slot=None,
        )
        task._legacy_published = True
        task._kv_result_report_tokens = {
            rank: token for rank in range(2 if silent_candidate else 1)
        }
        task.expected_transfers = 1
        receiver = object.__new__(transfer.Receiver)
        receiver._sessions_lock = threading.Lock()
        receiver._sessions = {}
        receiver._shutdown = True
        receiver._sleep_tracker = SleepWriterTracker() if enable_kv_sleep else None
        receiver._sender_ep_instance_map = {}
        receiver._fabric_export_lock = threading.Lock()
        receiver._registrar = SimpleNamespace(
            self_rank_info=SimpleNamespace(
                instance_name="gen-original", instance_rank=3, fabric_export=None
            )
        )
        receiver._dealers = {
            endpoint: SimpleNamespace(
                try_send=Mock(return_value=initial_cancel_queued), try_receive=lambda: None
            )
            for endpoint in ("ctx", "ctx-unused")
        }
        receiver.send_cancel_to_senders = Mock(wraps=receiver.send_cancel_to_senders)
        rx = object.__new__(transfer.RxSession)
        rx.__dict__.update(
            lock=threading.Lock(),
            request_id=601,
            _base_args=SimpleNamespace(params=transfer.DisaggregatedParams(disagg_request_id=601)),
            _enforce_physical_ownership=False,
            _uses_legacy_bounce=False,
            _kv_tasks=[task],
            _terminal_status=None,
            _closed=False,
            _aux_buffer=None,
            aux_slot=None,
            _aux_expected_writers=0,
            _aux_writer_reports=set(),
            _aux_slot_quarantined=False,
            _writer_wait_expired=False,
            _legacy_quiesced_writers=set(),
            kv_cache_size_bytes=0,
            _receiver=receiver,
            _sender_endpoints={"ctx", "ctx-unused"} if silent_candidate else {"ctx"},
            _cancelled_sender_endpoints=set(),
            _sleep_sender_info=None,
            _retirement=None,
            _logical_outcomes=transfer._LogicalOutcomes(),
        )
        receiver._sessions[601] = weakref.ref(rx)
        task.bind_logical_outcomes(rx._logical_outcomes)
        if result_status == transfer.AgentResult.NOT_SUBMITTED:
            rx._sleep_sender_info = ("old", ("ctx",))
            rx._timeout_s = 1.0
            rx._exception = None
            rx._need_aux = False
            rx._cancel_notification_started = False
            receiver._sender_ep_instance_map["boot"] = SimpleNamespace(
                instance_name="old", sender_endpoints=["ctx"]
            )
            receiver._dealers["ctx"].try_receive = Mock(
                side_effect=[sender._no_submission_msg(601, 0, token), None]
            )
            assert rx.wait_complete(blocking=True) == transfer.WaitResult.FAILED
            assert not receiver._sender_ep_instance_map
        else:
            rx.process_kv_agent_result(
                peer_rank=0,
                receiver_slice_id=0,
                is_last_slice=True,
                status=result_status,
                kv_result_report_token=token,
            )
        if cancel_before_close:
            rx._publication_lock = threading.Lock()
            rx.notify_cancel()
        assert rx.close() is True
        return rx

    ordinary = _make_rx(transfer.AgentResult.FAILED, enable_kv_sleep=False)._receiver
    ordinary.send_cancel_to_senders.assert_not_called()
    assert ordinary._sleep_tracker is None

    proven_rx = _make_rx(transfer.AgentResult.NOT_SUBMITTED, cancel_before_close=True)
    assert proven_rx._kv_tasks[0]._unsubmitted_writers == {0}
    assert not proven_rx._receiver._sleep_tracker
    proven_rx._receiver.send_cancel_to_senders.assert_not_called()

    cancelled = _make_rx(transfer.AgentResult.FAILED, cancel_before_close=True)._receiver
    assert not cancelled._sleep_tracker.cancels.live
    assert cancelled._sleep_tracker.pending
    assert cancelled._dealers["ctx"].try_send.call_count == (1 if initial_cancel_queued else 2)
    assert bool(cancelled._sleep_tracker.cancels.closed) == (not initial_cancel_queued)

    unproven_rx = _make_rx(transfer.AgentResult.FAILED)
    receiver = unproven_rx._receiver
    receiver.send_cancel_to_senders.assert_called_once_with(601, {"ctx"}, nonblocking=True)
    receiver._registrations = {}
    receiver._dealers["ctx"].try_send.return_value = True
    receiver.drain_rank_info_replies()
    receiver._sleep_tracker.cancels._next_retry = 0
    receiver.drain_rank_info_replies()
    assert receiver.send_cancel_to_senders.call_count == (1 if initial_cancel_queued else 2)
    if not initial_cancel_queued:
        receiver.send_cancel_to_senders.assert_called_with(
            601, {"ctx"}, nonblocking=True, receiver_identity=("gen-original", 3), writer=None
        )
    assert receiver._sleep_tracker.pending[(601, 0)].tokens == {(transfer.WriteMetaType.KV, token)}
    receiver._process_session_quiesced([b"SESSION_QUIESCED", b"1", b"601"])
    assert receiver._sleep_tracker
    receiver._process_session_quiesced([b"SESSION_QUIESCED", b"0", b"601"])
    assert not receiver._sleep_tracker

    assert not _make_rx(transfer.AgentResult.FAILED_QUIESCED)._receiver._sleep_tracker
    for status in (
        transfer.AgentResult.NOT_SUBMITTED,
        transfer.AgentResult.FAILED_QUIESCED,
        transfer.AgentResult.SUCCESS,
    ):
        receiver = _make_rx(transfer.AgentResult.FAILED)._receiver
        proof = transfer._make_kv_result_msg(0, 601, 0, True, status, kv_result_report_token=token)
        receiver._process_kv_agent_result(b"ctx", [*proof[:-1], b"incorrect-token!"])
        receiver._process_kv_agent_result(
            b"ctx",
            transfer._make_kv_result_msg(
                0, 601, 0, False, transfer.AgentResult.SUCCESS, kv_result_report_token=token
            ),
        )
        assert receiver._sleep_tracker
        receiver._process_kv_agent_result(b"ctx", proof)
        assert not receiver._sleep_tracker

    receiver = _make_rx(transfer.AgentResult.FAILED)._receiver
    receiver._sleep_tracker.pending[(601, 0)].tokens.add((transfer.WriteMetaType.AUX, token))
    receiver._process_kv_agent_result(b"ctx", proof)
    assert receiver._sleep_tracker
    receiver._process_aux_agent_result(
        b"ctx",
        transfer._make_aux_result_msg(
            0, 601, transfer.AgentResult.SUCCESS, kv_result_report_token=token
        ),
    )
    assert not receiver._sleep_tracker

    receiver = _make_rx(transfer.AgentResult.FAILED)._receiver
    receiver._sleep_tracker.pending[(601, 0)].tokens.add((transfer.WriteMetaType.AUX, token))
    receiver._process_kv_agent_result(
        b"ctx",
        transfer._make_kv_result_msg(
            0, 601, 0, True, transfer.AgentResult.NOT_SUBMITTED, kv_result_report_token=token
        ),
    )
    assert not receiver._sleep_tracker

    # The receive can be collected before a refused cancellation or a lost ACK is retried.
    rx = _make_rx(transfer.AgentResult.FAILED, silent_candidate=True)
    receiver = rx._receiver
    rx_ref = weakref.ref(rx)
    del rx
    assert rx_ref() is None
    receiver._ownership_poisoned = None
    del receiver.send_cancel_to_senders
    receiver._registrar.self_rank_info.instance_name = "gen-new"
    delivered = []

    def try_cancel(endpoint, message):
        assert receiver._sessions_lock.acquire(blocking=False)
        receiver._sessions_lock.release()
        delivered.append((endpoint, tuple(message)))
        return True

    for endpoint, dealer in receiver._dealers.items():
        dealer.try_send.side_effect = lambda message, ep=endpoint: try_cancel(ep, message)
    sender = SimpleNamespace(
        _loaded_remote_agents_lock=threading.Lock(),
        _sessions_lock=threading.Lock(),
        _peer_requests_lock=threading.Lock(),
        _shutdown_requested=False,
        _agent_failed=False,
        _ownership_poisoned=None,
        _sessions={99: object()},
        _pending_session_quiescence=set(),
        _peer_requests={},
        _send_task_queues=[],
        _pending_settlements=[],
        _unreleased_statuses=[],
    )
    tw = object.__new__(transfer.TransferWorker)
    tw.__dict__.update(_sender=sender, _receiver=receiver, _retirement_watchdog=None)
    with pytest.raises(RuntimeError, match="unretired sends"):
        tw.prepare_sleep()
    assert set(delivered) == {
        (endpoint, (b"CANCEL_SESSION", b"601", b"gen-original", b"3"))
        for endpoint in ("ctx", "ctx-unused")
    }
    sender._sessions.clear()
    monkeypatch.setattr(transfer, "_SLEEP_DRAIN_TIMEOUT_S", 0.0)
    monkeypatch.setattr(receiver._sleep_tracker, "_WAIT_SECONDS", 0.01)
    with pytest.raises(RuntimeError, match="retirement unconfirmed"):
        tw.prepare_sleep()
    receiver._process_session_quiesced([b"SESSION_QUIESCED", b"0", b"601"])
    with pytest.raises(RuntimeError, match="retirement unconfirmed"):
        tw.prepare_sleep()
    # The silent, unused ADP candidate still needs proof.
    assert set(receiver._sleep_tracker.pending) == {(601, 1)}
    monkeypatch.setattr(transfer, "_SLEEP_DRAIN_TIMEOUT_S", 2)
    waiting = threading.Event()
    wait = receiver._sleep_tracker._changed.wait

    before_retry = len(delivered)

    def wait_for_reply(timeout):
        if len(delivered) <= before_retry + 2:
            return wait(timeout)
        waiting.set()
        return wait(timeout)

    def reply():
        if waiting.wait(timeout=2):
            receiver._process_session_quiesced([b"SESSION_QUIESCED", b"1", b"601"])

    receiver._sleep_tracker._changed.wait = wait_for_reply
    listener = threading.Thread(target=reply)
    listener.start()
    tw.prepare_sleep()
    listener.join(timeout=2)
    assert receiver._sleep_fenced and not receiver._sleep_tracker


def test_parked_receiver_checks_the_original_writer_before_retirement(monkeypatch) -> None:
    receiver = object.__new__(transfer.Receiver)
    tracker = SleepWriterTracker()
    token = b"0123456789abcdef"
    tracker.track(
        {(715, 0): {(transfer.WriteMetaType.KV, token)}}, ("gen", 0), set(), ("old", ("ctx",))
    )
    dealer = Mock()
    receiver.__dict__.update(
        _shutdown=True,
        _sleep_tracker=tracker,
        _sessions_lock=threading.Lock(),
        _sessions={},
        _dealers={"ctx": dealer},
        _sender_ep_instance_map={
            "boot": SimpleNamespace(instance_name="old", sender_endpoints=["ctx"])
        },
    )
    ack = [transfer.MessageType.SESSION_QUIESCED, b"0", b"715"]
    receiver._process_session_quiesced(ack)
    receiver._process_session_quiesced([*ack, b"incorrect-token!"])
    assert tracker
    rejection = transfer._make_kv_result_msg(
        0, 715, 0, True, transfer.AgentResult.NOT_SUBMITTED, kv_result_report_token=token
    )
    dealer.try_receive.side_effect = [[*rejection[:-1], b"incorrect-token!"], None]
    receiver._drain_writer_rejections()
    assert tracker and "boot" in receiver._sender_ep_instance_map
    # A replacement can replay a lost refusal on a new socket only for the
    # exact publication it rejected, without a reverse registration.
    _, replacement, _ = _make_sleep_worker(dp_size=1, peer_requests={})
    replacement._messenger = Mock()
    info = _make_recv_req_info(715, token)
    replacement._respond_with_kv(
        b"first", [b"REQUEST_DATA", info.to_bytes(), token, transfer.msgpack.packb(("old", 0))]
    )
    replacement._messenger.send.assert_called_once_with([b"first", *rejection])
    replacement._messenger.send.reset_mock()
    cancel = [transfer.MessageType.CANCEL_SESSION, b"715", b"gen", b"0", b"old", token]
    replacement._handle_cancel_session([*cancel[:-1], b"incorrect-token!"], b"new")
    replacement._handle_cancel_session([*cancel[:3], b"1", *cancel[4:]], b"new")
    replacement._messenger.send.assert_not_called()
    with monkeypatch.context() as patch:
        # The new writer has never learned GEN's 900-second receive deadline.
        later = transfer.time.monotonic() + 900
        patch.setattr(transfer.time, "monotonic", lambda: later)
        replacement._handle_cancel_session(cancel, b"new")
    replacement._messenger.send.assert_called_once_with([b"new", *rejection])
    receiver._next_rejection_poll = 0
    dealer.try_receive.side_effect = [replacement._messenger.send.call_args.args[0][1:], None]
    tracker.wait_for_retirement(receiver, transfer.time.monotonic() + 2)
    assert not tracker and not receiver._sender_ep_instance_map

    tracker.track(
        {(715, 0): {(transfer.WriteMetaType.KV, token)}}, ("gen", 0), set(), ("old", ("ctx",))
    )
    receiver._process_session_quiesced([*ack, token])
    assert not tracker


def test_writer_overflow_blocks_only_kv_release(worker, monkeypatch):
    receiver = worker._receiver = object.__new__(transfer.Receiver)
    receiver.shutdown = Mock()
    receiver._sessions_lock = threading.Lock()
    receiver._sessions = {}
    receiver._shutdown = False
    receiver._pre_cancelled_rids = {}
    tracker = receiver._sleep_tracker = SleepWriterTracker()
    monkeypatch.setattr(tracker, "_MAX_WRITERS", 1)
    token = {(transfer.WriteMetaType.AUX, b"token")}
    tracker.track({(1, 0): token}, ("gen", 0), {"ctx"})
    session = Mock(_enforce_physical_ownership=False, disagg_request_id=2)
    receiver.setup_session(session)
    assert receiver._get_session(2) is session
    tracker.quiesced(1, 0)
    assert not tracker

    tracker.track({(2, 0): token, (3, 0): token}, ("gen", 0), {"ctx"})
    assert set(tracker.pending) == {(2, 0)}
    tracker.quiesced(2, 0)
    assert tracker and not tracker.pending
    with pytest.raises(RuntimeError, match="restart decode"):
        worker.prepare_sleep()
    session = Mock(_enforce_physical_ownership=False, disagg_request_id=4)
    receiver.setup_session(session)
    assert receiver._get_session(4) is session


def test_replacement_invalidates_route_without_retiring_writes(monkeypatch):
    from tensorrt_llm._torch.disaggregation.native import kv_sleep, messenger, registration

    tracker = SleepWriterTracker()
    sender = SimpleNamespace(instance_name="old", sender_endpoints=["ctx0", "ctx1"])
    receiver = object.__new__(transfer.Receiver)
    receiver.__dict__.update(
        _shutdown=True,
        _rank_info_auth_key=b"key",
        _sessions_lock=threading.Lock(),
        _sender_ep_instance_map={"bootstrap": sender},
        send_cancel_to_senders=Mock(),
    )
    token = {(transfer.WriteMetaType.KV, b"token")}
    tracker.track({(3, 0): token, (3, 1): token}, ("gen", 0), set(), ("old", ("ctx0", "ctx1")))
    dealers = {}

    def connect(mode, endpoint):
        dealers[endpoint] = Mock()
        return dealers[endpoint]

    def replies(*args, **kwargs):
        _, nonce, _ = dealers["ctx0"].try_send.call_args.args[0]
        for name, rank, challenge in (
            (b"old", b"0", nonce),
            (b"new", b"1", nonce),
            (b"new", b"0", b"stale"),
            (b"new", b"0", nonce),
        ):
            assert len(tracker.pending) == 2
            proof = kv_sleep.writer_proof(b"key", challenge, "ctx0", name, rank)
            yield "ctx0", [name, rank, proof]
        raise TimeoutError("ctx1 unavailable")

    monkeypatch.setattr(messenger, "ZMQMessenger", connect)
    monkeypatch.setattr(messenger, "receive_ready_replies", replies)
    monkeypatch.setattr(registration, "os", SimpleNamespace(listdir=lambda _: range(5)))
    monkeypatch.setattr(registration.resource, "getrlimit", lambda _: (84, 84))
    tracker._check_replacements(receiver, float("inf"))
    assert not dealers
    # With 80 free descriptors only one probe fits above the control reserve.
    monkeypatch.setattr(registration.resource, "getrlimit", lambda _: (85, 85))
    tracker.progress_drain(receiver)
    probe = tracker._probe
    probe.join(timeout=2)
    assert not probe.is_alive()
    tracker._next_retry = float("inf")
    tracker.progress_drain(receiver)
    assert tracker._probe is probe
    assert receiver.send_cancel_to_senders.call_count == 1
    assert set(dealers) == {"ctx0"}
    assert set(tracker.pending) == {(3, 0), (3, 1)}
    assert not receiver._sender_ep_instance_map
    assert receiver._reap_at == 0.0
    for dealer in dealers.values():
        dealer.stop.assert_called_once()


def test_sleep_refuses_exported_kv_fabric(worker, monkeypatch):
    from tensorrt_llm._torch.disaggregation.native import fabric_writer

    monkeypatch.setattr(fabric_writer, "_refusal_reason", None)

    sender = worker._sender
    sender._agent_failed = False
    sender._shutdown_requested = False
    sender._ownership_poisoned = None
    sender._sessions_lock = threading.Lock()
    sender._peer_requests_lock = threading.Lock()
    sender._sessions = {}
    sender._pending_session_quiescence = set()
    sender._peer_requests = {}
    sender._send_task_queues = []
    sender._pending_settlements = []
    sender._unreleased_statuses = set()
    sender._sleep_fenced = False
    sender._fabric = Mock()

    rank_info = SimpleNamespace(fabric_export=b"exported-fabric-handles")
    tw = SimpleNamespace(
        prepare_sleep=transfer.TransferWorker.prepare_sleep.__get__(
            worker, transfer.TransferWorker
        ),
        stop_for_sleep=transfer.TransferWorker.stop_for_sleep.__get__(
            worker, transfer.TransferWorker
        ),
    )
    worker._receiver = SimpleNamespace(
        _fabric_export_lock=threading.Lock(),
        _fabric_export_done=True,
        _registrar=SimpleNamespace(self_rank_info=rank_info),
        _sessions_lock=threading.Lock(),
        _sessions={},
        _ownership_poisoned=None,
        _sleep_tracker=SleepWriterTracker(),
        reap_dealers=Mock(),
        require_shared_progress_locked=Mock(),
        _sender_ep_instance_map={},
        _sleep_fenced=False,
    )
    worker._retirement_watchdog = None
    worker.prepare_shutdown = Mock()

    # prepare_sleep refuses while fabric handles were exported, before fencing or shutting down.
    with pytest.raises(RuntimeError, match="imported KV fabric mappings"):
        tw.prepare_sleep()
    assert sender._sleep_fenced is False
    worker.prepare_shutdown.assert_not_called()
    assert fabric_writer.refusal_reason() is None

    # stop_for_sleep also refuses before prepare_shutdown / release_after_kv_unmap.
    from tensorrt_llm.runtime.kv_cache_manager_v2 import ResourceBusyError

    sender._sleep_fenced = True
    with pytest.raises(ResourceBusyError, match="imported KV fabric mappings"):
        tw.stop_for_sleep()
    worker.prepare_shutdown.assert_not_called()

    # Without an active fabric export, prepare_sleep latches _fabric_export_done and fences.
    sender._sleep_fenced = False
    rank_info.fabric_export = None
    worker._receiver._fabric_export_done = False
    tw.prepare_sleep()
    assert worker._receiver._fabric_export_done is True
    assert sender._sleep_fenced is True


class _DrainQueue(queue.Queue[object]):
    def __init__(self) -> None:
        super().__init__()
        self.items: list[object] = []

    def put(self, item: object, block: bool = True, timeout: float | None = None) -> None:
        self.items.append(item)
        if isinstance(item, threading.Event):
            item.set()
        super().put(item, block=block, timeout=timeout)


def _make_recv_req_info(
    rid: int,
    token: bytes,
    *,
    aux_slot: int | None = None,
    slice_id: int = 0,
    context_first: bool = False,
    wants_no_submission_result: bool = False,
    instance_rank: int = 0,
) -> transfer.RecvReqInfo:
    import numpy as np

    return transfer.RecvReqInfo(
        sender_req_id=rid,
        instance_name="gen",
        instance_rank=instance_rank,
        block_ids_per_layer_groups=[np.array([0], dtype=np.int64)],
        unique_rid=rid,
        aux_slot=aux_slot,
        slice_id=slice_id,
        context_first=context_first,
        wants_no_submission_result=wants_no_submission_result,
        kv_result_report_token=token,
    )


def _make_sleep_worker(
    *,
    dp_size: int,
    peer_requests: dict[int, dict[int, transfer.RecvReqInfo]],
    retired_rids: dict[int, float] | None = None,
    instance_rank: int = 0,
    per_rank_endpoint: bool = False,
) -> tuple[transfer.TransferWorker, transfer.Sender, _DrainQueue]:
    task_queue = _DrainQueue()
    sender = object.__new__(transfer.Sender)
    sender.__dict__.update(
        _loaded_remote_agents_lock=threading.Lock(),
        _sessions_lock=threading.Lock(),
        _peer_requests_lock=threading.Lock(),
        _shutdown_requested=False,
        _agent_failed=False,
        _ownership_poisoned=None,
        _enforce_physical_ownership=False,
        _context_first_ownership=False,
        _instance_rank=instance_rank,
        _num_threads=1,
        _sessions={},
        _peer_requests={rid: dict(infos) for rid, infos in peer_requests.items()},
        _peer_requests_timestamps={rid: 0.0 for rid in peer_requests},
        _pre_cancelled_rids={},
        _routed_cancels={},
        _expired_publication_fences={},
        _expired_bounce_requests={},
        _pending_session_quiescence=set(),
        _retired_rids=dict(retired_rids or {}),
        _sleep_fenced=False,
        _send_task_queues=[task_queue],
        _pending_settlements=[{}],
        _unreleased_statuses=[],
        _registrar=SimpleNamespace(
            self_rank_info=SimpleNamespace(
                instance_name="ctx", instance_rank=instance_rank, dp_size=dp_size
            ),
            get_peer_rank_info=lambda _name, rank: SimpleNamespace(
                self_endpoint=f"gen-ep-{rank}" if per_rank_endpoint else "gen-ep"
            ),
        ),
    )
    tw = object.__new__(transfer.TransferWorker)
    tw.__dict__.update(
        _sender=sender,
        _receiver=SimpleNamespace(
            _sessions_lock=threading.Lock(),
            _sessions={},
            _shutdown_requested=False,
            _ownership_poisoned=None,
            _sleep_tracker=SleepWriterTracker(),
            reap_dealers=Mock(),
            require_shared_progress_locked=Mock(),
            _sender_ep_instance_map={},
            _fabric_export_lock=threading.Lock(),
            _registrar=SimpleNamespace(self_rank_info=SimpleNamespace(fabric_export=None)),
        ),
        _retirement_watchdog=None,
        _worker_threads=[],
    )
    return tw, sender, task_queue


def test_sleep_refusal_retries_without_holding_the_worker_barrier(
    worker: transfer.TransferWorker,
) -> None:
    _, sender, _ = _make_sleep_worker(dp_size=1, peer_requests={})
    sender._device_id = 0
    sender._sleep_fenced = True
    sender._thread_local = threading.local()
    tasks = queue.Queue()
    sender._send_task_queues = [tasks]
    drained = threading.Event()
    delivered = threading.Event()
    messages = []

    def try_send(frames: list[bytes]) -> bool:
        if not drained.is_set():
            return False
        messages.append(frames)
        delivered.set()
        return True

    sender._get_or_connect_thread_dealer = Mock(return_value=SimpleNamespace(try_send=try_send))
    token = b"0123456789abcdef"
    info = _make_recv_req_info(701, token, wants_no_submission_result=True)
    sender._respond_with_kv(b"peer", [b"REQUEST_DATA", info.to_bytes(), token])
    barrier = threading.Event()
    tasks.put(barrier)
    thread = threading.Thread(target=sender._process_task_queue, args=(0,))
    thread.start()
    try:
        assert barrier.wait(2) and not messages
        drained.set()
        assert delivered.wait(2)
        assert messages == [sender._no_submission_msg(701, 0, token)]
    finally:
        tasks.put(None)
        thread.join(2)


def test_prepare_sleep_single_dp_gen_first_fails_kv_and_aux_unblocks_rx_session() -> None:
    rid = 701
    aux_slot = 5
    token0 = b"0123456789abcdef"
    token1 = b"fedcba9876543210"
    info0 = _make_recv_req_info(
        rid,
        token0,
        aux_slot=aux_slot,
        slice_id=0,
        context_first=False,
        wants_no_submission_result=False,
    )
    tw0, sender0, queue0 = _make_sleep_worker(
        dp_size=1, peer_requests={rid: {0: info0}}, instance_rank=0
    )

    tw0.prepare_sleep()
    tw0.stop_for_sleep()

    assert sender0._sleep_fenced is True
    assert sender0._peer_requests == {}
    assert rid in sender0._pre_cancelled_rids
    assert rid in sender0._routed_cancels
    expected_rank0_kv = transfer._make_kv_result_msg(
        0, rid, 0, True, transfer.AgentResult.FAILED, kv_result_report_token=token0
    )
    expected_rank0_aux = transfer._make_aux_result_msg(
        0, rid, transfer.AgentResult.FAILED, kv_result_report_token=token0
    )
    assert len(queue0.items) == 3
    barrier, first, second = queue0.items
    assert first == ("gen-ep", expected_rank0_kv)
    assert second == ("gen-ep", expected_rank0_aux)
    assert isinstance(barrier, threading.Event) and barrier.is_set()
    assert isinstance(first, tuple) and isinstance(second, tuple)

    info1 = _make_recv_req_info(
        rid,
        token1,
        aux_slot=aux_slot,
        slice_id=0,
        context_first=False,
        wants_no_submission_result=False,
    )
    _, sender1, queue1 = _make_sleep_worker(dp_size=1, peer_requests={}, instance_rank=1)
    sender1._sleep_fenced = True
    sender1._respond_with_kv(b"peer", [b"REQUEST_DATA", info1.to_bytes(), token1])
    rank1_messages = [message for endpoint, message in queue1.items if endpoint == "gen-ep"]
    assert rank1_messages == [
        transfer._make_kv_result_msg(
            1, rid, 0, True, transfer.AgentResult.FAILED, kv_result_report_token=token1
        ),
        transfer._make_aux_result_msg(
            1, rid, transfer.AgentResult.FAILED, kv_result_report_token=token1
        ),
    ]

    task = transfer.KVRecvTask(
        unique_rid=rid,
        chunk=Mock(),
        slice_id=0,
        params=transfer.DisaggregatedParams(disagg_request_id=rid),
        aux_slot=aux_slot,
    )
    task._legacy_published = True
    task.status = transfer.TaskStatus.TRANSFERRING
    task.expected_transfers = 2
    task._kv_result_report_tokens = {0: token0, 1: token1}
    aux_buffer = Mock()
    receiver = object.__new__(transfer.Receiver)
    receiver.__dict__.update(
        _sessions_lock=threading.Lock(),
        _sessions={},
        _shutdown=True,
        _sleep_tracker=None,
        _registrar=SimpleNamespace(
            self_rank_info=SimpleNamespace(instance_name="gen", instance_rank=0)
        ),
    )
    rx = object.__new__(transfer.RxSession)
    rx.__dict__.update(
        lock=threading.Lock(),
        request_id=rid,
        _base_args=SimpleNamespace(params=transfer.DisaggregatedParams(disagg_request_id=rid)),
        _enforce_physical_ownership=False,
        _uses_legacy_bounce=False,
        _kv_tasks=[task],
        _terminal_status=None,
        _exception=None,
        _closed=False,
        _need_aux=True,
        _aux_buffer=aux_buffer,
        aux_slot=aux_slot,
        _aux_count=0,
        _aux_expected_writers=2,
        _aux_writer_reports=set(),
        _aux_status=transfer.TaskStatus.INIT,
        _aux_physical_owner=None,
        _first_gen_log_probs=None,
        _aux_slot_quarantined=False,
        _timeout_s=None,
        _writer_wait_start=None,
        _writer_wait_expired=False,
        _cancel_notification_started=False,
        _legacy_quiesced_writers=set(),
        kv_cache_size_bytes=0,
        _receiver=receiver,
        _sender_endpoints={"ctx0", "ctx1"},
        _cancelled_sender_endpoints=set(),
        _sleep_sender_info=None,
        _retirement=None,
        _logical_outcomes=transfer._LogicalOutcomes(),
    )
    receiver._sessions[rid] = weakref.ref(rx)
    task.bind_logical_outcomes(rx._logical_outcomes)

    # Post-fence refusal from rank 1 alone leaves the 2-writer receive waiting on rank 0.
    receiver._process_kv_agent_result(b"ctx1", rank1_messages[0])
    receiver._process_aux_agent_result(b"ctx1", rank1_messages[1])
    assert rx.status == transfer.SessionStatus.ERROR
    assert rx.failed_receive_awaits_writers() is True
    assert rx.close() is False
    aux_buffer.free_slot.assert_not_called()

    # Delivering rank 0's prepare_sleep() KV + AUX failures unblocks close and frees aux_slot.
    receiver._process_kv_agent_result(b"ctx0", first[1])
    receiver._process_aux_agent_result(b"ctx0", second[1])
    assert rx.failed_receive_awaits_writers() is False
    assert rx.close() is True
    assert rx._aux_slot_quarantined is False
    assert rx.aux_slot is None
    aux_buffer.free_slot.assert_called_once_with(aux_slot)


@pytest.mark.parametrize(
    (
        "dp_size",
        "context_first",
        "wants_no_submission",
        "aux_slot",
        "slice_id",
        "expected_status",
        "expected_terminal",
    ),
    [
        pytest.param(
            1,
            False,
            True,
            3,
            0,
            transfer.AgentResult.NOT_SUBMITTED,
            True,
            id="single_dp_gen_first_bounce",
        ),
        pytest.param(2, False, False, 3, 0, None, False, id="adp_gen_first_non_bounce_silent"),
        pytest.param(
            2,
            False,
            True,
            3,
            0,
            transfer.AgentResult.NOT_SUBMITTED,
            False,
            id="adp_gen_first_bounce",
        ),
        pytest.param(
            1,
            True,
            False,
            3,
            0,
            transfer.AgentResult.FAILED,
            True,
            id="single_dp_ctx_first_no_aux",
        ),
        pytest.param(
            2, True, False, 3, 0, transfer.AgentResult.FAILED, True, id="adp_ctx_first_no_aux"
        ),
        pytest.param(
            2,
            True,
            True,
            3,
            0,
            transfer.AgentResult.NOT_SUBMITTED,
            True,
            id="adp_ctx_first_bounce",
        ),
        pytest.param(
            1,
            False,
            False,
            3,
            1,
            transfer.AgentResult.FAILED,
            True,
            id="single_dp_gen_first_non_zero_slice_no_aux",
        ),
        pytest.param(
            1,
            False,
            False,
            None,
            0,
            transfer.AgentResult.FAILED,
            True,
            id="single_dp_gen_first_no_aux_slot",
        ),
    ],
)
def test_prepare_sleep_unclaimed_peer_publication_notifications(
    dp_size: int,
    context_first: bool,
    wants_no_submission: bool,
    aux_slot: int | None,
    slice_id: int,
    expected_status: transfer.AgentResult | None,
    expected_terminal: bool,
) -> None:
    rid = 702
    token = b"abcdef0123456789"
    info = _make_recv_req_info(
        rid,
        token,
        aux_slot=aux_slot,
        slice_id=slice_id,
        context_first=context_first,
        wants_no_submission_result=wants_no_submission,
    )
    tw, sender, task_queue = _make_sleep_worker(dp_size=dp_size, peer_requests={rid: {0: info}})

    tw.prepare_sleep()
    tw.resume_transfers()
    assert sender._peer_requests == {rid: {0: info}}
    assert not sender._pre_cancelled_rids
    assert len(task_queue.items) == 1 and task_queue.items.pop().is_set()

    tw.prepare_sleep()
    tw.stop_for_sleep()
    assert sender._sleep_fenced is True
    assert sender._peer_requests == {}
    assert rid in sender._pre_cancelled_rids
    assert rid in sender._routed_cancels
    assert rid in sender._expired_publication_fences
    if expected_status is None:
        assert len(task_queue.items) == 1
        assert isinstance(task_queue.items[0], threading.Event) and task_queue.items[0].is_set()
    else:
        expected_msg = transfer._make_kv_result_msg(
            0, rid, slice_id, expected_terminal, expected_status, kv_result_report_token=token
        )
        assert len(task_queue.items) == 2
        assert isinstance(task_queue.items[0], threading.Event) and task_queue.items[0].is_set()
        assert task_queue.items[1] == ("gen-ep", expected_msg)


@pytest.mark.parametrize("rollback", [False, True], ids=["while_sleeping", "after_rollback"])
def test_prepare_sleep_multi_rank_gen_first_post_fence_fails_kv_and_aux(rollback: bool) -> None:
    rid = 703
    aux_slot = 6
    token_r0_c0 = b"1000000000000000"
    token_r1_c0 = b"2000000000000000"
    token_r1_c1 = b"3000000000000000"
    info_gen0 = _make_recv_req_info(
        rid,
        token_r0_c0,
        aux_slot=aux_slot,
        slice_id=0,
        context_first=False,
        wants_no_submission_result=False,
        instance_rank=0,
    )
    tw0, sender0, queue0 = _make_sleep_worker(
        dp_size=1,
        peer_requests={rid: {0: info_gen0}},
        instance_rank=0,
        per_rank_endpoint=True,
    )

    tw0.prepare_sleep()
    tw0.stop_for_sleep()

    assert sender0._sleep_fenced is True
    assert rid in sender0._expired_publication_fences
    assert rid in sender0._routed_cancels
    assert rid in sender0._pre_cancelled_rids
    assert len(queue0.items) == 3
    assert queue0.items[1] == (
        "gen-ep-0",
        transfer._make_kv_result_msg(
            0, rid, 0, True, transfer.AgentResult.FAILED, kv_result_report_token=token_r0_c0
        ),
    )
    assert queue0.items[2] == (
        "gen-ep-0",
        transfer._make_aux_result_msg(
            0, rid, transfer.AgentResult.FAILED, kv_result_report_token=token_r0_c0
        ),
    )
    assert isinstance(queue0.items[0], threading.Event) and queue0.items[0].is_set()
    queue0.items.clear()

    if rollback:
        tw0.resume_transfers()
        assert sender0._sleep_fenced is False

    info_gen1_c0 = _make_recv_req_info(
        rid,
        token_r1_c0,
        aux_slot=aux_slot,
        slice_id=0,
        context_first=False,
        wants_no_submission_result=False,
        instance_rank=1,
    )
    sender0._respond_with_kv(b"peer", [b"REQUEST_DATA", info_gen1_c0.to_bytes(), token_r1_c0])

    assert not sender0._pending_session_quiescence
    assert sender0._peer_requests == {}
    ctx0_messages = [message for endpoint, message in queue0.items if endpoint == "gen-ep-1"]
    assert ctx0_messages == [
        transfer._make_kv_result_msg(
            0, rid, 0, True, transfer.AgentResult.FAILED, kv_result_report_token=token_r1_c0
        ),
        transfer._make_aux_result_msg(
            0, rid, transfer.AgentResult.FAILED, kv_result_report_token=token_r1_c0
        ),
    ]

    info_gen1_c1 = _make_recv_req_info(
        rid,
        token_r1_c1,
        aux_slot=aux_slot,
        slice_id=0,
        context_first=False,
        wants_no_submission_result=False,
        instance_rank=1,
    )
    _, sender1, queue1 = _make_sleep_worker(dp_size=1, peer_requests={}, instance_rank=1)
    sender1._sleep_fenced = True
    sender1._respond_with_kv(b"peer", [b"REQUEST_DATA", info_gen1_c1.to_bytes(), token_r1_c1])
    ctx1_messages = [message for endpoint, message in queue1.items if endpoint == "gen-ep"]
    assert ctx1_messages == [
        transfer._make_kv_result_msg(
            1, rid, 0, True, transfer.AgentResult.FAILED, kv_result_report_token=token_r1_c1
        ),
        transfer._make_aux_result_msg(
            1, rid, transfer.AgentResult.FAILED, kv_result_report_token=token_r1_c1
        ),
    ]

    task = transfer.KVRecvTask(
        unique_rid=rid,
        chunk=Mock(),
        slice_id=0,
        params=transfer.DisaggregatedParams(disagg_request_id=rid),
        aux_slot=aux_slot,
    )
    task._legacy_published = True
    task.status = transfer.TaskStatus.TRANSFERRING
    task.expected_transfers = 2
    task._kv_result_report_tokens = {0: token_r1_c0, 1: token_r1_c1}
    aux_buffer = Mock()
    receiver = object.__new__(transfer.Receiver)
    receiver.__dict__.update(
        _sessions_lock=threading.Lock(),
        _sessions={},
        _shutdown=True,
        _sleep_tracker=None,
        _registrar=SimpleNamespace(
            self_rank_info=SimpleNamespace(instance_name="gen", instance_rank=1)
        ),
    )
    rx = object.__new__(transfer.RxSession)
    rx.__dict__.update(
        lock=threading.Lock(),
        request_id=rid,
        _base_args=SimpleNamespace(params=transfer.DisaggregatedParams(disagg_request_id=rid)),
        _enforce_physical_ownership=False,
        _uses_legacy_bounce=False,
        _kv_tasks=[task],
        _terminal_status=None,
        _exception=None,
        _closed=False,
        _need_aux=True,
        _aux_buffer=aux_buffer,
        aux_slot=aux_slot,
        _aux_count=0,
        _aux_expected_writers=2,
        _aux_writer_reports=set(),
        _aux_status=transfer.TaskStatus.INIT,
        _aux_physical_owner=None,
        _first_gen_log_probs=None,
        _aux_slot_quarantined=False,
        _timeout_s=None,
        _writer_wait_start=None,
        _writer_wait_expired=False,
        _cancel_notification_started=False,
        _legacy_quiesced_writers=set(),
        kv_cache_size_bytes=0,
        _receiver=receiver,
        _sender_endpoints={"ctx0", "ctx1"},
        _cancelled_sender_endpoints=set(),
        _sleep_sender_info=None,
        _retirement=None,
        _logical_outcomes=transfer._LogicalOutcomes(),
    )
    receiver._sessions[rid] = weakref.ref(rx)
    task.bind_logical_outcomes(rx._logical_outcomes)

    receiver._process_kv_agent_result(b"ctx1", ctx1_messages[0])
    receiver._process_aux_agent_result(b"ctx1", ctx1_messages[1])
    assert rx.status == transfer.SessionStatus.ERROR
    assert rx.failed_receive_awaits_writers() is True
    assert rx.close() is False
    aux_buffer.free_slot.assert_not_called()

    receiver._process_kv_agent_result(b"ctx0", ctx0_messages[0])
    receiver._process_aux_agent_result(b"ctx0", ctx0_messages[1])
    assert rx.failed_receive_awaits_writers() is False
    assert rx.close() is True
    assert rx._aux_slot_quarantined is False
    assert rx.aux_slot is None
    aux_buffer.free_slot.assert_called_once_with(aux_slot)


@pytest.mark.parametrize("rollback", [False, True], ids=["while_sleeping", "after_rollback"])
def test_prepare_sleep_multi_rank_ctx_first_post_fence_fails_kv_only(rollback: bool) -> None:
    rid = 704
    token0 = b"4000000000000000"
    token1 = b"5000000000000000"
    info0 = _make_recv_req_info(
        rid,
        token0,
        aux_slot=3,
        slice_id=0,
        context_first=True,
        wants_no_submission_result=False,
        instance_rank=0,
    )
    tw0, sender0, queue0 = _make_sleep_worker(
        dp_size=1, peer_requests={rid: {0: info0}}, instance_rank=0, per_rank_endpoint=True
    )

    tw0.prepare_sleep()
    tw0.stop_for_sleep()
    assert rid in sender0._expired_publication_fences
    queue0.items.clear()
    if rollback:
        tw0.resume_transfers()

    info1 = _make_recv_req_info(
        rid,
        token1,
        aux_slot=3,
        slice_id=0,
        context_first=True,
        wants_no_submission_result=False,
        instance_rank=1,
    )
    sender0._respond_with_kv(b"peer", [b"REQUEST_DATA", info1.to_bytes(), token1])

    ctx0_messages = [message for endpoint, message in queue0.items if endpoint == "gen-ep-1"]
    assert ctx0_messages == [
        transfer._make_kv_result_msg(
            0, rid, 0, True, transfer.AgentResult.FAILED, kv_result_report_token=token1
        )
    ]
    assert not sender0._pending_session_quiescence
    assert sender0._peer_requests == {}


@pytest.mark.parametrize(
    ("wants_no_submission", "rank_state", "expected_terminal"),
    [
        pytest.param(False, "unselected", None, id="non_bounce_silent"),
        pytest.param(True, "unselected", False, id="bounce_unselected_non_terminal"),
        pytest.param(True, "live_session", True, id="bounce_live_session_terminal"),
        pytest.param(True, "retired_rid", True, id="bounce_retired_rid_terminal"),
        pytest.param(
            True, "retry_of_live_session", True, id="bounce_retry_of_live_session_terminal"
        ),
    ],
)
def test_prepare_sleep_adp_gen_first_post_rollback_multi_rank(
    wants_no_submission: bool,
    rank_state: str,
    expected_terminal: bool | None,
) -> None:
    rid = 705
    sender_req_id = 704 if rank_state == "retry_of_live_session" else rid
    token0 = b"6000000000000000"
    token1 = b"7000000000000000"
    info0 = _make_recv_req_info(
        rid,
        token0,
        aux_slot=4,
        slice_id=0,
        context_first=False,
        wants_no_submission_result=wants_no_submission,
        instance_rank=0,
    )
    tw, sender, task_queue = _make_sleep_worker(
        dp_size=2, peer_requests={rid: {0: info0}}, instance_rank=0, per_rank_endpoint=True
    )

    tw.prepare_sleep()
    tw.stop_for_sleep()
    assert rid in sender._expired_publication_fences
    task_queue.items.clear()
    tw.resume_transfers()
    assert sender._sleep_fenced is False

    if rank_state == "live_session":
        sender._sessions[rid] = object()
    elif rank_state == "retired_rid":
        sender._retired_rids[rid] = 1.0
    elif rank_state == "retry_of_live_session":
        sender._sessions[sender_req_id] = object()

    info1 = _make_recv_req_info(
        rid,
        token1,
        aux_slot=4,
        slice_id=0,
        context_first=False,
        wants_no_submission_result=wants_no_submission,
        instance_rank=1,
    )
    info1.sender_req_id = sender_req_id
    dealer_messages: list[list[bytes]] = []
    sender._dealers = {"gen-ep-1": SimpleNamespace(send=dealer_messages.append)}
    sender._respond_with_kv(b"peer", [b"REQUEST_DATA", info1.to_bytes(), token1])

    assert sender._peer_requests == {}
    assert not sender._pending_session_quiescence
    assert dealer_messages == []
    if wants_no_submission:
        assert expected_terminal is not None
        expected_msg = transfer._make_kv_result_msg(
            0,
            rid,
            0,
            expected_terminal,
            transfer.AgentResult.NOT_SUBMITTED,
            kv_result_report_token=token1,
        )
        assert task_queue.items == [("gen-ep-1", expected_msg)]
    else:
        assert task_queue.items == []


@pytest.mark.parametrize("rollback", [False, True], ids=["while_sleeping", "after_rollback"])
def test_prepare_sleep_explicit_routed_cancel_restores_session_quiesced(rollback: bool) -> None:
    rid = 706
    token0 = b"8000000000000000"
    token1 = b"9000000000000000"
    info0 = _make_recv_req_info(
        rid,
        token0,
        aux_slot=2,
        slice_id=0,
        context_first=False,
        wants_no_submission_result=False,
        instance_rank=0,
    )
    tw, sender, task_queue = _make_sleep_worker(
        dp_size=1, peer_requests={rid: {0: info0}}, instance_rank=0, per_rank_endpoint=True
    )

    tw.prepare_sleep()
    tw.stop_for_sleep()
    assert rid in sender._expired_publication_fences
    task_queue.items.clear()
    if rollback:
        tw.resume_transfers()

    sender._handle_cancel_session(
        [transfer.MessageType.CANCEL_SESSION, str(rid).encode("ascii"), b"gen", b"1"]
    )
    assert rid not in sender._expired_publication_fences
    assert rid in sender._routed_cancels
    assert rid in sender._pre_cancelled_rids
    assert task_queue.items == [transfer._SessionQuiescence(rid, 1, "gen-ep-1")]
    marker = task_queue.items.pop()
    assert isinstance(marker, transfer._SessionQuiescence)
    thread_dealer = Mock()
    sender._get_or_connect_thread_dealer = Mock(return_value=thread_dealer)
    assert sender._send_session_quiesced(marker) is True
    thread_dealer.try_send.assert_called_once_with(
        [transfer.MessageType.SESSION_QUIESCED, b"0", str(rid).encode("ascii")]
    )
    assert not sender._pending_session_quiescence

    info1 = _make_recv_req_info(
        rid,
        token1,
        aux_slot=2,
        slice_id=0,
        context_first=False,
        wants_no_submission_result=False,
        instance_rank=1,
    )
    dealer_messages: list[list[bytes]] = []
    sender._dealers = {"gen-ep-1": SimpleNamespace(send=dealer_messages.append)}
    sender._respond_with_kv(b"peer", [b"REQUEST_DATA", info1.to_bytes(), token1])

    assert dealer_messages == []
    assert sender._peer_requests == {}
    assert task_queue.items == [transfer._SessionQuiescence(rid, 1, "gen-ep-1")]
    cancel = [transfer.MessageType.CANCEL_SESSION, str(rid).encode(), b"gen", b"1", b"ctx", token1]
    sender._handle_cancel_session(cancel)
    sender._handle_cancel_session(cancel)
    bare, tagged = task_queue.items
    assert sender._send_session_quiesced(bare)
    assert sender._pending_session_quiescence == {tagged}
    assert sender._send_session_quiesced(tagged)
    assert thread_dealer.try_send.call_args.args[0] == [
        transfer.MessageType.SESSION_QUIESCED,
        b"0",
        str(rid).encode(),
        token1,
    ]
    assert not sender._pending_session_quiescence


def test_clear_session_atomic_retirement_and_prepare_sleep_skips_retired_rids() -> None:
    info_live = _make_recv_req_info(801, b"1111111111111111", aux_slot=2, instance_rank=3)
    info_unclaimed = _make_recv_req_info(802, b"2222222222222222", aux_slot=4, instance_rank=0)
    _, sender, _ = _make_sleep_worker(
        dp_size=1, peer_requests={801: {3: info_live}, 802: {0: info_unclaimed}}
    )
    sender._sessions[801] = object()
    snapshots: list[tuple[bool, bool, bool, bool]] = []

    class _LockExitProbe:
        def __init__(self) -> None:
            self._lock = threading.Lock()

        def __enter__(self) -> None:
            self._lock.acquire()

        def __exit__(self, *_exc: object) -> None:
            try:
                snapshots.append(
                    (
                        801 in sender._sessions,
                        801 in sender._retired_rids,
                        801 in sender._peer_requests,
                        801 in sender._peer_requests_timestamps,
                    )
                )
            finally:
                self._lock.release()

    sender.__dict__["_sessions_lock"] = _LockExitProbe()
    remove_req_info = Mock(wraps=sender._remove_req_info)
    sender._remove_req_info = remove_req_info

    sender.clear_session(801)

    assert snapshots == [(False, True, False, False)]
    remove_req_info.assert_not_called()
    assert sender._has_peer_publication_locked(801, 3) is True
    assert sender._has_peer_publication_locked(801, 0) is False

    sender.clear_session(802)

    remove_req_info.assert_called_once_with(802)
    assert 802 not in sender._retired_rids
    assert 802 not in sender._peer_requests
    assert 802 not in sender._peer_requests_timestamps

    retired_non_bounce = _make_recv_req_info(
        803,
        b"3333333333333333",
        aux_slot=1,
        context_first=False,
        wants_no_submission_result=False,
    )
    retired_bounce = _make_recv_req_info(
        804,
        b"4444444444444444",
        aux_slot=2,
        context_first=True,
        wants_no_submission_result=True,
    )
    tw, sender_sleep, task_queue = _make_sleep_worker(
        dp_size=1,
        peer_requests={803: {0: retired_non_bounce}, 804: {0: retired_bounce}},
        retired_rids={803: 1.0, 804: 1.0},
    )

    tw.prepare_sleep()
    tw.stop_for_sleep()

    assert sender_sleep._sleep_fenced is True
    assert sender_sleep._peer_requests == {}
    assert sender_sleep._peer_requests_timestamps == {}
    assert sender_sleep._pre_cancelled_rids == {}
    assert sender_sleep._routed_cancels == {}
    assert sender_sleep._expired_publication_fences == {}
    assert sender_sleep._expired_bounce_requests == {}
    assert len(task_queue.items) == 1
    assert isinstance(task_queue.items[0], threading.Event) and task_queue.items[0].is_set()


@pytest.mark.parametrize("reason", ["incompatible_peer", "active_receive", "watchdog_unretired"])
def test_prepare_sleep_refusal_preserves_peer_requests_and_fabric_export(reason: str) -> None:
    rid = 805
    info = _make_recv_req_info(
        rid,
        b"5555555555555555",
        aux_slot=1,
        context_first=False,
        wants_no_submission_result=False,
    )
    tw, sender, task_queue = _make_sleep_worker(dp_size=1, peer_requests={rid: {0: info}})
    tw._receiver._fabric_export_done = False
    tw._receiver._sleep_fenced = False

    if reason == "incompatible_peer":
        tw._receiver.require_shared_progress_locked.side_effect = RuntimeError(
            "TRTLLM_NIXL_NUM_THREADS=0 required"
        )
        expected = "TRTLLM_NIXL_NUM_THREADS"
    elif reason == "active_receive":
        tw._receiver._sessions = {999: object()}
        expected = "unretired receives"
    else:
        tw._retirement_watchdog = Mock(
            require_retired=Mock(side_effect=RuntimeError("watchdog still retiring"))
        )
        expected = "watchdog still retiring"

    with pytest.raises(RuntimeError, match=expected):
        tw.prepare_sleep()

    assert sender._sleep_fenced is False
    assert tw._receiver._sleep_fenced is False
    assert tw._receiver._fabric_export_done is False
    assert sender._peer_requests == {rid: {0: info}}
    assert sender._pre_cancelled_rids == {}
    assert sender._routed_cancels == {}
    assert sender._expired_publication_fences == {}
    assert task_queue.items == []


def test_wait_for_retirement_drains_burst_writer_rejections_without_throttling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    count = 100
    tracker = SleepWriterTracker()
    frames = []
    for rid in range(1, count + 1):
        token = f"{rid:016d}".encode()
        tracker.track(
            {(rid, 0): {(transfer.WriteMetaType.KV, token)}}, ("gen", 0), set(), ("old", ("ctx",))
        )
        frames.append(
            transfer._make_kv_result_msg(
                0, rid, 0, True, transfer.AgentResult.NOT_SUBMITTED, kv_result_report_token=token
            )
        )

    dealer = Mock()
    dealer.try_receive.side_effect = [*frames, None]
    receiver = object.__new__(transfer.Receiver)
    receiver.__dict__.update(
        _shutdown=True,
        _sessions_lock=threading.Lock(),
        _sessions={},
        _sleep_tracker=tracker,
        _dealers={"ctx": dealer},
        _sender_ep_instance_map={
            "boot": SimpleNamespace(instance_name="old", sender_endpoints=["ctx"])
        },
        _refresh_registrations=set(),
        _next_rejection_poll=transfer.time.monotonic() + 60.0,
    )
    monkeypatch.setattr(tracker, "_WAIT_SECONDS", 60.0)
    monkeypatch.setattr(
        tracker._changed,
        "wait_for",
        Mock(side_effect=AssertionError("burst rejections should drain before waiting")),
    )

    tracker.wait_for_retirement(receiver, transfer.time.monotonic() + 2.0)

    assert not tracker
    assert not receiver._sender_ep_instance_map
    assert dealer.try_receive.call_count == count + 1
