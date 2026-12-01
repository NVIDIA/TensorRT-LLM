# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import threading
import weakref
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from tensorrt_llm._torch.disaggregation.native import transfer
from tensorrt_llm._torch.disaggregation.nixl._agent_cpp import (
    BindingsNixlTransferStatus,
    TransferState,
)
from tensorrt_llm._torch.disaggregation.transceiver import KvCacheTransceiverV2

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
            _sender_ep_instance_map={"ctx": object()},
        ),
        _config=SimpleNamespace(
            device_id=0,
            agent_buffer_size_mb=17,
            agent_bounce_params=None,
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
    if not released:
        replacement = transfer._create_nixl_agent.return_value
        transfer._create_nixl_agent.assert_called_once_with(
            "ctx0", rank=0, world_size=1, agent_buffer_size_mb=17, agent_bounce_params=None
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


@pytest.mark.parametrize("owner", ["receive", "write"])
def test_recovery_retains_owners_until_they_are_physically_retired(worker, task, owner):
    sender, old = worker._sender, worker._agent
    status, retired = Mock(in_progress=True), threading.Event()
    if owner == "receive":
        worker._receiver._sessions[73] = object()
    else:
        task._native_inflight = 1
        sender._unreleased_statuses = [(status, task, retired)]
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
        sender._unreleased_statuses = [(Mock(in_progress=True), task, retired)]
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


def test_recovery_releases_terminal_outbound_handles_before_inbound_drain(worker, task):
    sender, old = worker._sender, worker._agent
    outbound_retired = threading.Event()
    status = Mock(in_progress=True, release=Mock(return_value=True))

    def complete(timeout_ms):
        assert timeout_ms == 0
        status.in_progress = False

    status.wait.side_effect = complete
    task._native_inflight = 1
    sender._unreleased_statuses = [(status, task, outbound_retired)]
    worker._receiver._sessions[73] = object()

    assert not worker._recover_transfer_agent(0)
    status.release.assert_called_once()
    assert outbound_retired.is_set() and task._native_inflight == 0
    assert worker._receiver._sessions
    old.shutdown.assert_not_called()

    worker._receiver._sessions.clear()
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


def _disconnect_status():
    status = Mock(in_progress=False)
    status.wait.return_value = False
    status.release.return_value = True
    status.last_status_str.return_value = "NIXL_ERR_REMOTE_DISCONNECT"
    return status


def _ok_status():
    return Mock(in_progress=False, wait=Mock(return_value=True), release=Mock(return_value=True))


@pytest.mark.parametrize("sibling_succeeds", [False, True])
def test_remote_disconnect_refreshes_peer_after_drain_without_fencing_unrelated_peers(
    worker, task, sibling_succeeds
):
    sender, agent = worker._sender, worker._agent
    sender._agent_failed = False
    sender._loaded_remote_agents.add("other0")
    sender._remote_agent_descriptors["other0"] = b"other"
    sender._recover_agent.side_effect = worker._recover_transfer_agent

    # An unrelated peer stays active while the disconnected peer refreshes.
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
        # Once decode11 drains, it invalidates and reloads without fencing other0.
        agent.invalidate_remote_agent.assert_called_once_with("decode11")
        agent.load_remote_agent.assert_called_once_with("decode11", b"peer")
        assert sender._peer_transfer_counts == {"other0": 1}
        assert not sender._deferred_remote_agents
        assert not sender._agent_failed
        assert sender._agent_generation == 0
        agent.shutdown.assert_not_called()

    agent.submit_transfer_requests.return_value = _ok_status()
    assert submit(sender, task, 0) == (True, None)
    assert not sender._peer_disconnect_failures
    assert not sender._peer_rebuild_descriptors


def test_repeated_remote_disconnect_escalates_to_bounded_agent_rebuild(worker, task, monkeypatch):
    sender, old = worker._sender, worker._agent
    sender._agent_failed = False
    sender._loaded_remote_agents.add("other0")
    sender._remote_agent_descriptors["other0"] = b"other"
    now = [0.0]
    monkeypatch.setattr(transfer, "time", SimpleNamespace(monotonic=lambda: now[0]))
    receive_active = [True]

    def fence_unless_receiving(fence):
        if receive_active[0]:
            return False
        fence()
        return True

    sender._fence_unless_receiving = fence_unless_receiving
    sender._recover_agent.side_effect = worker._recover_transfer_agent

    old.submit_transfer_requests.side_effect = lambda _req: _disconnect_status()

    # Attempt 1 refreshes immediately; attempt 2 backs off 1s before refreshing.
    assert submit(sender, task, 0) == (False, "NIXL_ERR_REMOTE_DISCONNECT")
    assert old.invalidate_remote_agent.call_count == 1
    assert old.load_remote_agent.call_count == 1
    assert sender._agent_generation == 0

    assert submit(sender, task, 0) == (False, "NIXL_ERR_REMOTE_DISCONNECT")
    assert old.invalidate_remote_agent.call_count == 1
    with pytest.raises(transfer._TransferNotSubmittedError):
        submit(sender, task, 0)
    now[0] += 1.1

    # Attempt 3 stays peer-local while a receive is live.
    assert submit(sender, task, 0) == (False, "NIXL_ERR_REMOTE_DISCONNECT")
    assert sender._agent_generation == 0
    assert not sender._agent_failed
    old.shutdown.assert_not_called()

    # Once receives drain, the next disconnect rebuilds the local agent once.
    receive_active[0] = False
    now[0] += 1.1
    assert submit(sender, task, 0) == (False, "NIXL_ERR_REMOTE_DISCONNECT")
    assert sender._agent_generation == 1
    assert not sender._agent_failed
    old.shutdown.assert_called_once()

    replacement = worker._agent
    assert replacement is not old
    replacement.submit_transfer_requests.side_effect = lambda req: (
        _ok_status() if req.remote_name == "other0" else _disconnect_status()
    )

    # Further disconnects for the same unchanged descriptor do not rebuild again,
    # while healthy peers remain usable.
    for _ in range(transfer._PEER_DISCONNECT_ATTEMPTS_BEFORE_RECOVERY + 1):
        assert submit(sender, task, 1) == (False, "NIXL_ERR_REMOTE_DISCONNECT")
        assert submit(sender, task, 1, "other0") == (True, None)
        now[0] += 1.1
    assert sender._agent_generation == 1
    replacement.shutdown.assert_not_called()

    # A successful transfer on the rebuilt agent clears the unchanged-descriptor guard,
    # so a later independent disconnect episode can rebuild again.
    replacement.submit_transfer_requests.side_effect = lambda _req: _ok_status()
    assert submit(sender, task, 1) == (True, None)
    assert "decode11" not in sender._peer_rebuild_descriptors

    # A new descriptor from the peer also resets disconnect state without needing a transfer.
    sender._peer_rebuild_descriptors["decode11"] = b"peer"
    sender._peer_disconnect_failures["decode11"] = 2
    fresh = SimpleNamespace(instance_name="decode", instance_rank=11, transfer_engine_info=b"fresh")
    monkeypatch.setattr(transfer.RankInfo, "from_bytes", Mock(return_value=fresh))
    sender._register_peer_rank(b"", [transfer.MessageType.REGISTER_RANK_INFO, b""])
    assert not sender._peer_disconnect_failures
    assert "decode11" not in sender._peer_rebuild_descriptors

    replacement.submit_transfer_requests.side_effect = lambda _req: _disconnect_status()
    for _ in range(transfer._PEER_DISCONNECT_ATTEMPTS_BEFORE_RECOVERY):
        assert submit(sender, task, 1) == (False, "NIXL_ERR_REMOTE_DISCONNECT")
        now[0] += 1.1
    assert sender._agent_generation == 2
    replacement.shutdown.assert_called_once()


def test_disconnect_rebuild_guard_blocks_subsequent_metadata_load_rebuild(
    worker, task, monkeypatch
):
    sender, old = worker._sender, worker._agent
    sender._agent_failed = False
    now = [0.0]
    monkeypatch.setattr(transfer, "time", SimpleNamespace(monotonic=lambda: now[0]))
    sender._recover_agent.side_effect = worker._recover_transfer_agent
    old.submit_transfer_requests.side_effect = lambda _req: _disconnect_status()

    for _ in range(transfer._PEER_DISCONNECT_ATTEMPTS_BEFORE_RECOVERY):
        assert submit(sender, task, 0) == (False, "NIXL_ERR_REMOTE_DISCONNECT")
        now[0] += 1.1
    assert sender._agent_generation == 1
    assert sender._peer_rebuild_descriptors == {"decode11": b"peer"}

    replacement = worker._agent
    assert replacement is not old
    replacement.submit_transfer_requests.side_effect = lambda _req: _disconnect_status()
    assert submit(sender, task, 1) == (False, "NIXL_ERR_REMOTE_DISCONNECT")
    assert "decode11" in sender._deferred_remote_agents

    # Three metadata-load failures for the same unchanged descriptor must not rebuild again.
    replacement.load_remote_agent.side_effect = RuntimeError("NIXL_ERR_INVALID_PARAM")
    for _ in range(transfer._PEER_LOAD_ATTEMPTS_BEFORE_RECOVERY):
        now[0] += 1.1
        with pytest.raises(transfer._TransferNotSubmittedError):
            submit(sender, task, 1)
    assert sender._agent_generation == 1
    assert not sender._agent_failed
    replacement.shutdown.assert_not_called()


def test_grouped_partial_success_clears_completed_peer_and_refreshes_disconnected_peer(
    worker, task
):
    sender, agent = worker._sender, worker._agent
    sender._agent_failed = False
    sender._loaded_remote_agents.add("other0")
    sender._remote_agent_descriptors["other0"] = b"other"
    sender._peer_disconnect_failures = {"other0": 2}
    sender._peer_rebuild_descriptors = {"other0": b"other"}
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
    assert "other0" not in sender._peer_rebuild_descriptors
    assert sender._peer_disconnect_failures == {"decode11": 1}
    agent.invalidate_remote_agent.assert_called_once_with("decode11")
    agent.load_remote_agent.assert_called_once_with("decode11", b"peer")
    assert sender._agent_generation == 0


def test_same_peer_grouped_partial_success_preserves_disconnect_escalation(worker, task):
    sender, old = worker._sender, worker._agent
    sender._agent_failed = False
    sender._peer_disconnect_failures = {"decode11": 2}
    sender._peer_rebuild_descriptors = {}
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
    assert sender._agent_generation == 1
    assert not sender._agent_failed
    assert sender._peer_rebuild_descriptors == {"decode11": b"peer"}
    old.shutdown.assert_called_once()


def test_sibling_success_on_fenced_generation_preserves_rebuild_guard(worker, task):
    sender, old = worker._sender, worker._agent
    sender._agent_failed = False
    sender._peer_disconnect_failures = {"decode11": 2}
    sender._peer_rebuild_descriptors = {}
    # Defer recovery execution to model an in-flight sibling finishing before async rebuild runs.
    sender._recover_agent = Mock()

    sibling = SimpleNamespace(remote_name="decode11")
    with sender._peer_transfers(
        (sibling,),
        on_release=lambda: sender._clear_peer_disconnect_failures_locked({"decode11"}, 0),
    ):
        old.submit_transfer_requests.return_value = _disconnect_status()
        assert submit(sender, task, 0) == (False, "NIXL_ERR_REMOTE_DISCONNECT")
        assert sender._agent_failed
        assert sender._peer_rebuild_descriptors == {"decode11": b"peer"}
    # The sibling's success finalized while generation 0 was fenced must not clear the guard.
    assert sender._peer_rebuild_descriptors == {"decode11": b"peer"}
    assert worker._recover_transfer_agent(0)
    assert sender._agent_generation == 1
    assert sender._peer_rebuild_descriptors == {"decode11": b"peer"}
