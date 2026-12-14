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
            agent_progress_thread_delay_us=2000,
            agent_num_workers=2,
            agent_enable_numa_affinity=True,
            enable_fabric_d2d_transfer=False,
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
            enable_fabric_d2d_transfer=False,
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


def test_recovery_preserves_fabric_d2d_enabled_and_keeps_deregister_gates_sticky(worker, task):
    """Recovery forwards enable_fabric_d2d_transfer=True and keeps deregistration gates sticky."""
    sender, receiver, old = worker._sender, worker._receiver, worker._agent
    worker._config.enable_fabric_d2d_transfer = True
    sender._fabric_d2d_enabled = True
    receiver._fabric_d2d_enabled = True

    status = Mock(in_progress=False)
    status.wait.return_value, status.release.return_value = False, False
    status.last_status_str.return_value = "fabric error"
    old.submit_transfer_requests.return_value = status
    old.fabric_d2d_quiesced = True
    sender._recover_agent.side_effect = worker._recover_transfer_agent

    # Replacement simulates a runtime fabric probe fallback (fabric_d2d_enabled=False).
    replacement = transfer._create_nixl_agent.return_value
    replacement.fabric_d2d_enabled = False
    replacement.submit_transfer_requests.return_value = Mock(
        in_progress=False, wait=Mock(return_value=True), release=Mock(return_value=True)
    )

    assert not submit(sender, task, 0)[0]
    transfer._create_nixl_agent.assert_called_once_with(
        "ctx0",
        rank=0,
        world_size=1,
        agent_buffer_size_mb=17,
        agent_bounce_params=None,
        progress_thread_delay_us=2000,
        num_workers=2,
        enable_numa_affinity=True,
        enable_fabric_d2d_transfer=True,
    )
    assert sender._fabric_d2d_enabled is True
    assert receiver._fabric_d2d_enabled is True
    assert submit(sender, task, 1) == (True, None)


def test_recovery_and_prepare_shutdown_respect_unproven_fabric_quiescence(worker, task):
    """Failed copy-stream drain at agent shutdown keeps roots retained until proven idle."""
    sender, old = worker._sender, worker._agent
    retirement_event = threading.Event()
    status = Mock(in_progress=False)
    status.release.return_value = False
    with task.lock:
        task._native_inflight = 1
    sender._unreleased_statuses.append((status, task, retirement_event))
    sender._agent_failed = True
    old.fabric_d2d_quiesced = False

    # First recovery call sees fabric_d2d_quiesced=False: must keep roots and defer rebuild.
    assert worker._recover_transfer_agent(0) is False
    assert sender._fabric_teardown_unproven is True
    assert not retirement_event.is_set()
    assert task._native_inflight == 1
    assert len(sender._unreleased_statuses) == 1
    transfer._create_nixl_agent.assert_not_called()

    # prepare_shutdown while fabric teardown is unproven must raise and keep roots retained.
    worker._agent_recovery_stop = threading.Event()
    worker._agent_recovery_thread = None
    worker._receiver.shutdown = Mock()
    with pytest.raises(RuntimeError, match="failed to drain"):
        worker.prepare_shutdown()
    assert not retirement_event.is_set()
    assert task._native_inflight == 1
    sender._shutdown_requested = False

    # Once a retry proves completion via status.release()==True, recovery clears roots and completes.
    status.release.return_value = True
    assert worker._recover_transfer_agent(0) is True
    assert sender._fabric_teardown_unproven is False
    assert retirement_event.is_set()
    assert task._native_inflight == 0
    assert not sender._unreleased_statuses
    transfer._create_nixl_agent.assert_called_once()


def test_prepare_shutdown_retry_succeeds_after_retained_fabric_agent_quiesces(worker, task):
    """Retrying prepare_shutdown() directly rechecks retained agents/statuses and completes."""
    sender, old = worker._sender, worker._agent
    retirement_event = threading.Event()
    status = Mock(in_progress=False)
    status.release.return_value = False
    with task.lock:
        task._native_inflight = 1
    sender._unreleased_statuses.append((status, task, retirement_event))
    old.fabric_d2d_quiesced = False
    worker._agent_recovery_stop = threading.Event()
    worker._agent_recovery_thread = None
    worker._receiver.shutdown = Mock()
    worker._sender.shutdown = Mock()

    with pytest.raises(RuntimeError, match="failed to drain"):
        worker.prepare_shutdown()
    assert worker._agent is None
    assert sender._fabric_teardown_unproven is True
    assert not retirement_event.is_set()
    assert task._native_inflight == 1

    # Once the retained old agent's copy stream finishes draining, retrying prepare_shutdown()
    # directly (without recovery) must recognize quiescence, retire roots, and finish cleanly.
    old.fabric_d2d_quiesced = True
    worker.prepare_shutdown()
    assert sender._fabric_teardown_unproven is False
    assert retirement_event.is_set()
    assert task._native_inflight == 0
    assert not sender._unreleased_statuses
    worker._sender.shutdown.assert_called_once()
    worker._receiver.shutdown.assert_called_once()


def test_rootless_recovery_with_unquiesced_old_agent_does_not_block_shutdown(worker):
    """Recovery with nothing rooted leaves _fabric_teardown_unproven False so shutdown succeeds."""
    sender, old = worker._sender, worker._agent
    sender._agent_failed = True
    old.fabric_d2d_quiesced = False
    worker._receiver.shutdown = Mock()
    worker._sender.shutdown = Mock()
    worker._agent_recovery_stop = threading.Event()
    worker._agent_recovery_thread = None

    assert worker._recover_transfer_agent(0) is True
    replacement = worker._agent
    assert replacement is not old
    assert sender._fabric_teardown_unproven is False

    # Subsequent graceful prepare_shutdown must not raise and leaves replacement for shutdown().
    worker.prepare_shutdown()
    assert worker._agent is replacement
    replacement.shutdown.assert_not_called()
    worker._sender.shutdown.assert_called_once()
    worker._receiver.shutdown.assert_called_once()
