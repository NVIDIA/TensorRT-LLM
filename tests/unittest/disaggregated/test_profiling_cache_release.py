# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Transfer drain must precede pool release, and deregistration must follow it."""

import threading
from collections.abc import Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tensorrt_llm._torch.disaggregation.kv_cache_transceiver import KvCacheTransceiver
from tensorrt_llm._torch.disaggregation.native.kv_sleep import (
    KvTransportSleepAdapter,
    SleepWriterTracker,
)
from tensorrt_llm._torch.disaggregation.native.transfer import Receiver, Sender, TransferWorker
from tensorrt_llm._torch.disaggregation.transceiver import KvCacheTransceiverV2
from tensorrt_llm._torch.pyexecutor.kv_cache.memory_lifecycle import MemoryRegionLifecycle

pytestmark = pytest.mark.cpu_only


@pytest.fixture
def worker() -> Iterator[TransferWorker]:
    worker = object.__new__(TransferWorker)
    worker._retirement_watchdog = Mock()
    worker._sender = Mock(_recover_agent=None, _unreleased_statuses=[])
    worker._receiver = Mock(_fabric_export_lock=threading.Lock())
    worker._receiver._registrar.self_rank_info.fabric_export = None
    worker._rank_info_server = Mock()
    worker._agent = Mock(bounce_enabled=False)
    worker._registered_mem = [object()]
    worker._kv_registrations = worker._registered_mem.copy()
    worker._sender._loaded_remote_agents_lock = threading.Lock()
    worker._sender._agent_operation_gate.metadata.return_value = threading.Lock()
    worker._receiver._registrations = {}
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
    worker.kv_sleep_enabled = True
    tracker = worker._receiver._sleep_tracker
    tracker.wait_for_retirement.side_effect = RuntimeError("writer still active")
    with pytest.raises(RuntimeError, match="writer still active"):
        worker.prepare_shutdown()
    worker._receiver.shutdown.assert_not_called()
    worker._sender.shutdown.assert_not_called()
    tracker.wait_for_retirement.side_effect = None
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


def test_pact_kv_sleep_rejected_before_transport_fencing() -> None:
    from tensorrt_llm._torch.pyexecutor.py_executor import PyExecutor
    from tensorrt_llm.llmapi.llm_args import ExecutorMemoryType

    executor = object.__new__(PyExecutor)
    executor.resource_manager = SimpleNamespace(resource_managers={})
    executor._kv_memory_resources = Mock(return_value=[object()])
    transceiver = executor.kv_cache_transceiver = object.__new__(KvCacheTransceiverV2)
    executor.kv_region = MemoryRegionLifecycle()
    transceiver.sleep_participant = KvTransportSleepAdapter(transceiver)
    executor.kv_region.register("transfer", transceiver.sleep_participant)
    transceiver._fp4_mla_bridge_enabled = True
    executor.validate_sleep_tags([ExecutorMemoryType.MODEL_WEIGHTS_MAIN])
    with pytest.raises(NotImplementedError, match="PACT"):
        executor.validate_sleep_tags([ExecutorMemoryType.KV_CACHE])
    transceiver._fp4_mla_bridge_enabled = False
    transceiver._context_first_ownership = True
    with pytest.raises(NotImplementedError, match="PACT"):
        transceiver.sleep_participant.prepare_sleep()


def test_sleep_keeps_agent_and_listeners_and_refreshes_only_kv(
    worker: TransferWorker, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tensorrt_llm._torch.disaggregation.native import registration

    worker._config = SimpleNamespace(agent_buffer_size_mb=1, device_id=0, rx_timeout_s=60)
    worker._agent.bounce_enabled = True
    transceiver = object.__new__(KvCacheTransceiverV2)
    transceiver._shutdown_complete = True
    participant = KvTransportSleepAdapter(transceiver)
    transceiver._transfer_worker = worker
    transceiver.set_execution_stream(Mock(cuda_stream=0xABC0))
    sender = worker._sender
    sender._sessions_lock = threading.Lock()
    sender._peer_requests_lock = threading.Lock()
    sender._shutdown_requested = sender._agent_failed = False
    sender._ownership_poisoned = None
    worker._receiver._ownership_poisoned = None
    sender._sessions = {}
    sender._peer_requests = {}
    sender._pending_session_quiescence = set()
    sender._send_task_queues = []
    sender._dealers = {}
    sender._pending_settlements = []
    sender._worker_threads = []
    worker._receiver._sessions_lock = threading.Lock()
    worker._receiver._sessions = {1: object()}
    peer = SimpleNamespace(sender_endpoints=["a", "b"], shared_ucx_progress=False)
    worker._receiver._sender_ep_instance_map = {"ctx": peer}
    worker._receiver._sleep_tracker = None
    with pytest.raises(RuntimeError, match="KV sleep was not enabled"):
        worker.prepare_sleep()
    worker._receiver._sleep_tracker = SleepWriterTracker()
    worker._receiver._refresh_registrations = set()
    worker._receiver.require_shared_progress_locked = (
        Receiver.require_shared_progress_locked.__get__(worker._receiver)
    )
    with pytest.raises(RuntimeError, match="TRTLLM_NIXL_NUM_THREADS=0.*ctx"):
        worker.prepare_sleep()
    assert worker._receiver._refresh_registrations == {"ctx"}
    assert not sender._sleep_fenced and not worker._receiver._sleep_fenced
    peer.shared_ucx_progress = True
    worker._receiver._refresh_registrations.clear()
    transceiver.kv_transfer_timeout_ms = 60000
    for attr in (
        "_send_sessions",
        "_recv_sessions",
        "_send_reqs",
        "_recv_reqs",
        "_wait_reqs",
        "_cancelled_gen_receives",
        "_fatal_gen_admissions",
        "_receive_cancellation_intents",
        "_pending_rank_info_admissions",
        "_rank_info_start_failures",
        "_cancelled_receive_fences",
    ):
        setattr(transceiver, attr, {})
    transceiver._gen_deferred_receives = 1
    assert transceiver.has_pending_sleep_sessions()
    transceiver._gen_deferred_receives = 0
    for pending in (
        transceiver._send_reqs,
        transceiver._recv_reqs,
        transceiver._wait_reqs,
        transceiver._pending_rank_info_admissions,
    ):
        pending[1] = object()
        assert transceiver.has_pending_sleep_sessions()
        with pytest.raises(RuntimeError, match="await retirement"):
            participant.prepare_sleep()
        pending.clear()
    fence = Mock()
    fence.can_retire.side_effect = [False, True]
    transceiver._cancelled_receive_fences[1] = {0: fence}
    transceiver._recv_reqs[1] = object()
    assert transceiver.has_pending_sleep_sessions()
    fence.owner.close.assert_not_called()
    assert not transceiver.has_pending_sleep_sessions()
    fence.owner.close.assert_called_once_with()
    assert not transceiver._recv_reqs
    with pytest.raises(RuntimeError, match="unretired receives"):
        worker.prepare_sleep()
    assert not sender._sleep_fenced
    worker._receiver._sessions.clear()
    with monkeypatch.context() as patch:
        patch.setattr(registration, "os", Mock(listdir=Mock(return_value=range(5))))
        patch.setattr("resource.getrlimit", lambda _: (100, 100))
        with pytest.raises(RuntimeError, match="need 96 free"):
            worker.prepare_sleep()
        assert not sender._sleep_fenced
        worker._agent.deregister_memory.assert_not_called()
        patch.setattr(registration.os, "listdir", Mock(side_effect=OSError("no procfs")))
        with pytest.raises(RuntimeError, match="no procfs"):
            worker.prepare_sleep()
        assert not sender._sleep_fenced
    from tensorrt_llm.runtime.kv_cache_manager_v2 import ResourceBusyError

    region = MemoryRegionLifecycle()
    region.register("transfer", participant)
    later = Mock()
    region.register("later", later)
    for first in (True, False):
        region.prepare()
        assert sender._sleep_fenced
        if first:
            sender._unreleased_statuses = [object()]
        else:
            later.stop_before_kv_unmap.side_effect = ResourceBusyError("busy")
        with pytest.raises(ResourceBusyError):
            region.before_unmap()
        assert not region.unmapping
        region.abort()
        assert not sender._sleep_fenced and not worker._receiver._sleep_fenced
        sender._unreleased_statuses = []
    sender.shutdown.assert_not_called()
    worker.prepare_sleep()
    worker.stop_for_sleep()
    agent = worker._agent
    agent.deregister_memory.assert_not_called()
    registration = worker._registered_mem[0]
    auxiliary = object()
    worker._registered_mem.append(auxiliary)
    agent.deregister_memory.side_effect = RuntimeError("registration still pinned")
    with pytest.raises(RuntimeError, match="registration still pinned"):
        worker.release_after_kv_unmap()
    assert worker._registered_mem == [registration, auxiliary]
    agent.shutdown.assert_not_called()
    agent.deregister_memory.side_effect = None
    worker.release_after_kv_unmap()
    assert worker._registered_mem == [auxiliary]
    agent.shutdown.assert_not_called()
    sender.shutdown.assert_not_called()
    worker._receiver.shutdown.assert_not_called()
    worker._rank_info_server.shutdown.assert_not_called()
    worker._rank_info = Mock()
    worker._receiver._kv_binding_version = 0
    worker._receiver._refresh_registrations = set()
    agent.get_local_agent_desc.return_value = b"new"
    worker._register_kv_cache = Mock()
    participant._transport_state = "parked"
    monkeypatch.setattr("torch.cuda.set_device", Mock())
    participant.rebuild_after_kv_map()
    worker._register_kv_cache.assert_called_once()
    agent.set_scatter_order_stream.assert_called_once_with(0xABC0)
    assert worker._agent is agent
    assert worker._rank_info.transfer_engine_info == b"new"
    assert worker._receiver._kv_binding_version == 1
    assert worker._receiver._refresh_registrations == {"ctx"}
    assert sender._sleep_fenced
    transceiver._mapping = SimpleNamespace(rank=0, world_size=2)
    transceiver._instance_name = "gen"
    local = participant.wake_endpoints()
    for records in ([local], [local, local], [local, (1, "gen", 0)], [local, (1, "other", 1)]):
        with pytest.raises(RuntimeError, match="mismatched KV registration"):
            participant.publish_wake_endpoints(records)
        assert sender._sleep_fenced and worker._receiver._sleep_fenced
    participant.publish_wake_endpoints([(1, "gen", 1), local])
    assert not sender._sleep_fenced and not worker._receiver._sleep_fenced


def test_only_result_sends_retry_interruptibly() -> None:
    from unittest.mock import patch

    import zmq

    from tensorrt_llm._torch.disaggregation.native import transfer
    from tensorrt_llm._torch.disaggregation.native.messenger import ZMQMessenger

    receiver = object.__new__(transfer.Receiver)
    receiver._shutdown = True
    receiver._sessions_lock = threading.Lock()
    with ZMQMessenger("DEALER", "inproc://absent") as dealer:
        receiver._get_or_connect_dealer = Mock(return_value=dealer)
        with dealer._lock:
            assert not dealer.try_send([b"cancel"])
        with patch.object(dealer, "_socket") as socket:
            socket.send_multipart.side_effect = zmq.Again()
            with pytest.raises(transfer._RequestNotSent, match="queue full"):
                receiver._request_sender_data(dealer.endpoint, b"request", b"token")
            socket.send_multipart.assert_called_once_with(
                [transfer.MessageType.REQUEST_DATA, b"request", b"token"], flags=zmq.DONTWAIT
            )
            socket.send_multipart.side_effect = [zmq.Again(), None]
            dealer.send_interruptible([b"failed"], should_retry=lambda: True)
            assert socket.send_multipart.call_args.kwargs["flags"] == zmq.DONTWAIT
            socket.send_multipart.side_effect = zmq.Again()
            assert not dealer.try_send([b"cancel"])

    sender = object.__new__(Sender)
    sender._shutdown = True
    sender._sessions_lock = threading.Lock()
    sender._shutdown_requested = False
    sender._thread_local = threading.local()
    with sender._get_or_connect_thread_dealer("inproc://absent") as result:
        with patch.object(result, "_socket") as socket:
            socket.send_multipart.side_effect = [zmq.Again(), None]
            result.send([b"result"])
            assert socket.send_multipart.call_count == 2
            sender._shutdown_requested = True
            socket.send_multipart.side_effect = zmq.Again()
            with pytest.raises(zmq.Again):
                result.send([b"result"])


@pytest.mark.parametrize(
    "backend,threads,sleep,expected_threads,kv_enabled",
    [
        ("UCX", None, False, 8, False),
        ("UCX", "8", True, 8, False),
        ("UCX", "0", True, 0, True),
        ("UCX", "0", False, 0, False),
        ("LIBFABRIC", None, False, 8, False),
        ("LIBFABRIC", None, True, 8, False),
    ],
)
def test_sleep_preserves_nixl_progress(
    monkeypatch, worker, backend, threads, sleep, expected_threads, kv_enabled
) -> None:
    from tensorrt_llm._torch.disaggregation.native import transfer

    agent = Mock()
    agent.normalize_backend.side_effect = lambda backend: backend
    monkeypatch.setattr(transfer, "NixlTransferAgent", agent)
    monkeypatch.setenv("TRTLLM_NIXL_KVCACHE_BACKEND", backend)
    monkeypatch.delenv("UCX_RCACHE_ENABLE", raising=False)
    if threads is None:
        monkeypatch.delenv("TRTLLM_NIXL_NUM_THREADS", raising=False)
    else:
        monkeypatch.setenv("TRTLLM_NIXL_NUM_THREADS", threads)
    manager = SimpleNamespace(mapping=SimpleNamespace(rank=0, world_size=1))
    monkeypatch.setattr(transfer, "use_pure_python_transfer_agent", lambda: False)
    if sleep and not kv_enabled:
        with pytest.raises(ValueError, match="enable_kv_sleep"):
            transfer.TransferWorkerConfig(manager, 0, "peer", enable_kv_sleep=True)
        return
    worker._config = transfer.TransferWorkerConfig(manager, 0, "peer", enable_kv_sleep=sleep)
    worker._rank_info = SimpleNamespace(instance_name="peer", instance_rank=0)
    assert worker._config.enable_kv_sleep is kv_enabled
    worker._new_agent()
    assert agent.call_args.kwargs["num_threads"] == expected_threads
    assert agent.call_args.kwargs.get("enable_kv_sleep", False) is kv_enabled
    if kv_enabled:
        assert agent.call_args.kwargs["engine_config"] == "RCACHE_ENABLE=n"
        monkeypatch.setenv("UCX_RCACHE_ENABLE", "try")
        with pytest.raises(ValueError, match="UCX_RCACHE_ENABLE"):
            transfer.TransferWorkerConfig(manager, 0, "peer", enable_kv_sleep=True)
    else:
        assert "engine_config" not in agent.call_args.kwargs


def test_registration_finishes_before_waiter_resumes(monkeypatch: pytest.MonkeyPatch) -> None:
    from tensorrt_llm._torch.disaggregation.native import registration
    from tensorrt_llm._torch.pyexecutor import py_executor as protocol
    from tensorrt_llm._torch.pyexecutor.kv_cache import memory_lifecycle
    from tensorrt_llm.llmapi.llm_args import ExecutorMemoryType

    clock = [1.0]
    wait = registration.wait

    def delayed_wait(
        futures: Iterable[Future], *, timeout: float
    ) -> tuple[set[Future], set[Future]]:
        result = wait(futures, timeout=timeout)
        clock[0] = 5.0
        return result

    monkeypatch.setattr("torch.cuda.set_device", Mock())
    monkeypatch.setattr(registration, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(registration, "wait", delayed_wait)
    monkeypatch.setattr(
        "tensorrt_llm._torch.pyexecutor.hang_detector.propagate_hard_kill",
        Mock(side_effect=AssertionError("completed registration must not kill the group")),
    )
    monkeypatch.setattr(protocol, "time", registration.time)
    monkeypatch.setattr(memory_lifecycle, "time", registration.time)
    transport = Mock(rebuild_timeout_s=3.0)
    transport.rebuild_after_kv_map.side_effect = lambda *, deadline: (
        registration.register_with_deadline(lambda: None, 0, deadline=deadline)
    )
    executor = object.__new__(protocol.PyExecutor)
    executor.dist = SimpleNamespace(world_size=1)
    executor._sleeping_memory_tags = {ExecutorMemoryType.KV_CACHE}
    executor._sleep_guard_managers = []
    executor._sleep_padding_dummies = []
    executor._kv_memory_resources = lambda: []
    executor.kv_region = MemoryRegionLifecycle()
    executor.kv_region.register("transfer", transport)
    executor.kv_region.parked = True
    executor.materialize_memory((ExecutorMemoryType.KV_CACHE,))
    transport.rebuild_after_kv_map.assert_called_once_with(deadline=4.0)
    assert not executor.kv_region.parked


@pytest.mark.parametrize("budget,expires", [(0.15, True), (120.0, False)])
@pytest.mark.parametrize("placement", ["single", "leader", "follower"])
def test_transport_rebuild_obeys_wake_deadline(
    worker: TransferWorker,
    monkeypatch: pytest.MonkeyPatch,
    budget: float,
    expires: bool,
    placement: str,
) -> None:
    import time
    from contextlib import nullcontext

    from tensorrt_llm._torch import virtual_memory
    from tensorrt_llm._torch.disaggregation.native import registration, transfer
    from tensorrt_llm._torch.pyexecutor import hang_detector
    from tensorrt_llm._torch.pyexecutor import py_executor as protocol
    from tensorrt_llm.executor.base_worker import BaseWorker
    from tensorrt_llm.llmapi.llm_args import ExecutorMemoryType

    entered, release, finished = threading.Event(), threading.Event(), threading.Event()
    monkeypatch.setattr(transfer.torch.cuda, "set_device", Mock())
    worker._config = SimpleNamespace(device_id=0, rx_timeout_s=60.0)

    def register() -> None:
        entered.set()
        try:
            assert release.wait(2)
        finally:
            finished.set()

    # Observe the configured wait budget without advancing the clock or
    # replacing the background thread or the future's real wait.
    waiting = threading.Event()
    wait_budget = []
    real_wait = registration.wait

    def wait_for_registration(
        futures: Iterable[Future],
        *,
        timeout: float,
    ) -> tuple[set[Future], set[Future]]:
        wait_budget.append(timeout)
        waiting.set()
        return real_wait(futures, timeout=min(timeout, 2))

    monkeypatch.setattr(registration, "wait", wait_for_registration)
    monkeypatch.setattr(worker, "_restore_kv_registrations", register)
    diagnostic = Mock()
    monkeypatch.setattr(registration.logger, "critical", diagnostic)
    fail_stop = Mock()
    monkeypatch.setattr(hang_detector, "propagate_hard_kill", fail_stop)
    endpoints = [(0, "new", "send-0", "ctx"), (1, "new", "send-1", "")]
    transport = Mock(rebuild_timeout_s=60.0)
    region = MemoryRegionLifecycle()
    publish = Mock(wraps=region.publish)
    monkeypatch.setattr(region, "publish", publish)
    region.register("transfer", transport)
    region.parked = True
    transport.wake_endpoints.return_value = endpoints[int(placement == "follower")]
    registered = []

    def rebuild(*, deadline: float) -> None:
        worker.restore_kv_registrations(deadline=deadline)
        registered.append(worker._agent)

    action = protocol._SleepWakeupAction
    transport.rebuild_after_kv_map.side_effect = rebuild
    monkeypatch.setattr(protocol.torch.cuda, "synchronize", Mock())
    monkeypatch.setattr(protocol.cudart, "cudaSetDevice", Mock())
    monkeypatch.setattr(protocol, "CUASSERT", Mock())
    monkeypatch.setattr(protocol, "set_thread_local_mpi_comm", Mock())
    monkeypatch.setattr(virtual_memory, "materialize_with_tag", Mock())

    group_failed = Mock()
    acks = []
    single = None
    cache_tag = ExecutorMemoryType.KV_CACHE
    if placement == "single":
        single = object.__new__(protocol.PyExecutor)
        single.dist = SimpleNamespace(world_size=1)
        single._sleeping_memory_tags = {cache_tag}
        single._sleep_guard_managers = []
        single._sleep_padding_dummies = []
        single._kv_memory_resources = lambda: []
        single.kv_region = region

        def wake_single(executor: protocol.PyExecutor = single) -> None:
            executor.materialize_memory((cache_tag.value,), deadline=time.monotonic() + budget)

        wake = wake_single
    elif placement == "leader":
        leader = object.__new__(BaseWorker)
        leader.doing_shutdown = True
        leader.rank = 0
        leader.llm_args = SimpleNamespace(parallel_config=SimpleNamespace(world_size=2))
        peer = {}

        def send(message: dict, **_: object) -> None:
            assert 0 < message["wake_remaining"] <= budget
            peer.update(message)

        def recv(**_: object) -> dict:
            return {
                "status": "ok",
                "rebuild_regions": True,
                "rebuild_timeout_s": 60.0,
                "region_record": {"transfer": endpoints[1]},
                "phase": peer["action"],
                "op_id": peer["op_id"],
            }

        leader.engine = SimpleNamespace(
            _sleep_wakeup_lock=threading.Lock(),
            control_action=lambda **_: nullcontext(),
            _sleep_wakeup_comm=SimpleNamespace(send=send, recv=recv, iprobe=lambda **_: True),
            needs_region_resume=lambda tags: True,
            kv_region=region,
        )
        leader._fail_stop_divergent_sleep_wakeup = group_failed

        def wake() -> None:
            leader._multi_rank_sleep_wakeup(
                "wakeup", [ExecutorMemoryType.KV_CACHE], deadline=time.monotonic() + budget
            )
    else:
        follower = object.__new__(protocol.PyExecutor)
        follower.device_id = 0
        follower.dist = SimpleNamespace(rank=1)
        follower.control_request_barrier = threading.Event()
        follower.control_request_barrier.set()
        follower.control_action_done = threading.Event()
        follower._active_control_id = "wake"
        follower.kv_region = region
        follower._run_mnnvl_checkpoint_resources = Mock()
        common = {
            "target_action": action.WAKEUP,
            "op_id": "wake",
            "tags": ["kv_cache"],
            "wake_remaining": budget,
        }

        def messages() -> Iterator[dict]:
            yield {**common, "action": action.MATERIALIZE}
            yield {**common, "action": action.REBUILD_REGIONS}
            if not expires:
                yield {
                    **common,
                    "action": action.COMMIT,
                    "materialized": True,
                    "await_publication": True,
                }
                yield {
                    **common,
                    "action": action.PUBLISH_REGIONS,
                    "region_records": [{"transfer": item} for item in endpoints],
                }
            yield {"action": action.SHUTDOWN}

        incoming = iter(messages())
        follower._sleep_wakeup_comm = SimpleNamespace(
            recv=lambda **_: next(incoming), send=lambda ack, **_: acks.append(ack)
        )
        wake = follower._sleep_wakeup_listener_loop

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(wake)
        try:
            assert entered.wait(1) and waiting.wait(1)
            assert not finished.is_set()
            if expires:
                if placement == "single":
                    with pytest.raises(
                        TimeoutError, match="Timed out re-registering KV transport memory"
                    ):
                        future.result(timeout=1)
                    assert single is not None and cache_tag in single._sleeping_memory_tags
                elif placement == "leader":
                    with pytest.raises(
                        RuntimeError, match="Timed out re-registering KV transport memory"
                    ):
                        future.result(timeout=1)
                    group_failed.assert_called_once()
                else:
                    future.result(timeout=1)
                    assert acks[1]["status"] == "error"
                    assert "Timed out re-registering KV transport memory" in acks[1]["error"]
                fail_stop.assert_called_once_with(diagnostics=False)
                message = diagnostic.call_args_list[0].args[0]
                assert "re-registration timed out" in message and "budget=" in message
                assert "wake deadline" in message and "kv_transfer_timeout_ms" in message
                transport.publish_wake_endpoints.assert_not_called()
                assert not registered
            else:
                assert wait_budget[0] > 60.0
                release.set()
                future.result(timeout=1)
                assert registered == [worker._agent]
                deadline = transport.rebuild_after_kv_map.call_args.kwargs["deadline"]
                assert publish.call_args.args[1] == deadline
                transport.publish_wake_endpoints.assert_called_once_with(
                    endpoints[:1] if placement == "single" else endpoints
                )
                if single is not None:
                    assert not single._sleeping_memory_tags
                fail_stop.assert_not_called()
        finally:
            release.set()
            assert finished.wait(1)
