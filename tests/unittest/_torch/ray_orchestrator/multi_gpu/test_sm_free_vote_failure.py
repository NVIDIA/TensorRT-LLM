# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Inject a live vote failure on two NVLink GPUs and verify Ray terminates both actors."""

import asyncio
import queue
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

ray = pytest.importorskip("ray")


class VoteWorker:
    def __init__(self, rank):
        from tensorrt_llm.executor.ray.gpu_worker import RayWorkerWrapper

        self.rank = rank
        ordinal = RayWorkerWrapper.physical_to_local_id(int(ray.get_gpu_ids()[0]))
        self.device = torch.device("cuda", ordinal)
        torch.cuda.set_device(self.device)

    def start_store(self, host):
        self.store = torch.distributed.TCPStore(host, 0, 2, True, wait_for_workers=False)
        return self.store.port

    def prepare(self, host, port):
        from tensorrt_llm._torch.distributed.communicator import Distributed
        from tensorrt_llm.executor.ray.vote_monitor import VoteSetup

        if self.rank:
            self.store = torch.distributed.TCPStore(host, port, 2, False)
        torch.distributed.init_process_group(
            "cpu:gloo,cuda:nccl",
            store=self.store,
            rank=self.rank,
            world_size=2,
            device_id=self.device,
        )
        self.setup = VoteSetup(self.store, self.rank)
        self.setup.timeout = float("inf")
        Distributed.vote_setup = self.setup

    def setup_engine(self, gate):
        from tensorrt_llm._torch.distributed.communicator import Distributed, TorchDist
        from tensorrt_llm.mapping import Mapping

        mapping = Mapping(world_size=2, tp_size=2, rank=self.rank, moe_tp_size=1, moe_ep_size=2)
        comm = Distributed.get(mapping)
        assert isinstance(comm, TorchDist) and not comm.cuda_object_collectives_enabled
        self.setup.gate = gate
        self.setup.configure(comm, True)
        self.poller = self.setup.thread
        assert self.setup.comm is Distributed.get(mapping)
        self.vote = comm._cuda_obj_sm_free[comm._cuda_obj_pg("world")]
        self.stream = comm._cuda_obj_stream
        # A later verify-head mapping replaces torch_comm(), not the watched transport.
        other = Distributed.get(
            Mapping(world_size=2, tp_size=2, rank=self.rank, moe_tp_size=2, moe_ep_size=1)
        )
        assert isinstance(other, TorchDist) and other is not comm
        assert not other.cuda_object_collectives_enabled
        self.mapping = mapping

    def healthy(self):
        from tensorrt_llm._torch.distributed.communicator import Distributed

        before = self.vote._seq
        result = Distributed.get(self.mapping).allgather(self.rank + 7)
        assert self.vote._seq > before
        return result

    def idle(self, enable):
        if enable:
            self.setup.drain()
            self.setup.timeout = 2
        else:
            # Replace the idle poller only after it has acknowledged stopping.
            self.setup.stop.set()
            self.poller.join(timeout=5)
            assert not self.poller.is_alive()
            self.setup.timeout = float("inf")
            self.setup.stop.clear()
            self.poller = threading.Thread(target=self.setup.watch, daemon=True)
            self.poller.start()

    def inject(self, fault):
        if self.rank == 0 and fault == "blocked_receiver":
            # The root finishes this one-round broadcast. Only the receiver is stuck.
            self.vote._fabric.put_word = lambda *args: None
        if self.rank == 1:
            if fault == "missing_peer":
                return  # Root returns with its stream waiting for our sequence.

            if fault == "blocked_receiver":
                sync = self.vote._fabric.sync

                def arm_after_enqueue():
                    self.setup.timeout = 2
                    sync()

                self.vote._fabric.sync = arm_after_enqueue
            if fault == "put_error":

                def fail_put(*args):
                    raise RuntimeError("injected sequence put failure")

                self.vote._fabric.put_word = fail_put
        with torch.cuda.stream(self.stream):
            self.vote.broadcast_bytes(b"" if self.rank == 0 else None, 0)
        if fault == "missing_peer":
            deadline = time.monotonic() + 5
            while self.vote._pending is None and time.monotonic() < deadline:
                time.sleep(0.01)
            assert not self.vote._pending.query()
            self.setup.timeout = 2

    def ping(self):
        return True


RemoteVoteWorker = ray.remote(num_gpus=1, max_restarts=1)(VoteWorker)


def _driver(workers):
    from tensorrt_llm.llmapi.engine_client.ray_executor import RayExecutor

    driver = object.__new__(RayExecutor)
    driver.master_address = ray.util.get_node_ip_address()
    driver.workers = list(workers)
    driver._memory_control_lock = threading.Lock()
    driver._publish_lock = threading.Lock()
    driver._shutdown_lock = threading.RLock()
    driver._shutdown_event = threading.Event()
    driver._setup_state = "workers"
    driver._owns_pg = False
    driver.has_start_local_cluser = False
    driver._memory_control_failed = False
    driver._memory_operation_active = None
    driver._memory_parked_tags = set()
    driver._fatal_error = None
    driver._results = {}
    driver.rpc_client = Mock()
    driver.setup_mainloop = Mock()
    return driver


class _Blocked:
    def __init__(self):
        self.entered = asyncio.Event()

    async def block(self):
        self.entered.set()
        await asyncio.sleep(90)

    async def wait(self):
        await self.entered.wait()


_RemoteBlocked = ray.remote(num_cpus=0)(_Blocked)


class _StartingWorker:
    def __init__(self, rank, signal):
        self.rank, self.signal = rank, signal

    def setup_engine(self, gate):
        from tensorrt_llm._errors import SymmetricMemoryRendezvousError

        if self.rank == 0:
            ray.get(self.signal.block.remote())
        else:
            ray.get(self.signal.wait.remote(), timeout=30)
            raise SymmetricMemoryRendezvousError("injected import failure")


_RemoteStartingWorker = ray.remote(num_cpus=0.25, max_restarts=1)(_StartingWorker)


@pytest.mark.gpu2
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_native_rendezvous_failure_stops_all_ray_workers(setup_ray_cluster, asynchronous):
    from tensorrt_llm._errors import SymmetricMemoryRendezvousError

    signal = _RemoteBlocked.remote()
    workers = [_RemoteStartingWorker.remote(rank, signal) for rank in range(2)]
    driver = _driver(workers)
    client = driver.rpc_client
    try:
        with pytest.raises(SymmetricMemoryRendezvousError, match="injected import failure"):
            if asynchronous:
                asyncio.run(asyncio.wait_for(driver.setup_engine_remote_async(), timeout=60))
            else:
                driver.setup_engine_remote()
        client.close.assert_called_once()
        assert not driver.workers
        for worker in workers:
            with pytest.raises(ray.exceptions.RayActorError):
                ray.get(worker.__ray_ready__.remote(), timeout=10)
        with pytest.raises(RuntimeError, match="failed"):
            asyncio.run(driver.init_workers_async())
    finally:
        for actor in [signal, *workers]:
            ray.kill(actor, no_restart=True)


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two NVLink GPUs")
@pytest.mark.gpu2
@pytest.mark.parametrize("fault", ["put_error", "missing_peer", "blocked_receiver"])
def test_live_vote_failure_stops_worker_group(fault, setup_ray_cluster):
    from tensorrt_llm.executor.utils import EngineDeadError
    from tensorrt_llm.llmapi.engine_client.ray_executor import _RemoteVoteGate

    worker = RemoteVoteWorker.options(
        runtime_env={"env_vars": {"TLLM_DISABLE_MPI": "1", "TLLM_CUDA_OBJECT_COLLECTIVES": "1"}}
    )
    workers = [worker.remote(rank) for rank in range(2)]
    driver = _driver(workers)
    pending = queue.Queue()
    driver._results = {0: SimpleNamespace(queue=pending)}
    try:
        port = ray.get(workers[0].start_store.remote(driver.master_address), timeout=90)
        ray.get([w.prepare.remote(driver.master_address, port) for w in workers], timeout=150)
        driver._vote_port = port
        driver._gate = _RemoteVoteGate.remote(2)
        if fault == "blocked_receiver":
            asyncio.run(driver.setup_engine_remote_async())
        else:
            driver.setup_engine_remote()
        assert ray.get([w.healthy.remote() for w in workers], timeout=20) == [[7, 8], [7, 8]]
        ray.get([w.idle.remote(True) for w in workers], timeout=10)
        time.sleep(3)  # An idle engine must outlive the injected two-second deadline.
        assert driver._fatal_error is None
        ray.get([w.idle.remote(False) for w in workers], timeout=10)
        injection = None
        if fault == "missing_peer":
            ray.get(workers[1].inject.remote(fault), timeout=10)
            ray.get(workers[0].inject.remote(fault), timeout=10)
        else:
            ray.get(workers[0].inject.remote(fault), timeout=10)
            injection = workers[1].inject.remote(fault)
        error = pending.get(timeout=20)
        if injection is not None:
            # The fault RPC may lose its reply to group teardown.
            with pytest.raises((ray.exceptions.RayActorError, ray.exceptions.RayTaskError)):
                ray.get(injection, timeout=10)
        assert isinstance(error, EngineDeadError)
        reason = str(driver._fatal_error)
        if fault == "put_error":
            assert "rank 1" in reason and "injected sequence put failure" in reason
        else:
            stalled_rank = 1 if fault == "blocked_receiver" else 0
            assert f"rank {stalled_rank}" in reason and "stalled" in reason
        with pytest.raises(EngineDeadError):
            with driver._memory_control(require_running=True):
                pytest.fail("failed group admitted a request")
        for w in workers:
            deadline = time.monotonic() + 10
            with pytest.raises(ray.exceptions.RayActorError):
                while time.monotonic() < deadline:
                    ray.get(w.ping.remote(), timeout=10)
                    time.sleep(0.05)
    finally:
        if driver._vote_monitor_stop is not None:
            driver._vote_monitor_stop.set()
        for w in workers:
            ray.kill(w, no_restart=True)


@pytest.mark.gpu2
def test_fatal_snapshot_cannot_hide_queued_success(monkeypatch):
    from tensorrt_llm.executor.utils import EngineDeadError
    from tensorrt_llm.llmapi.engine_client import rpc_proxy_mixin

    driver = _driver([])
    driver._setup_state = "ready"
    sent, retire = threading.Event(), threading.Event()

    class PublishingQueue(queue.Queue):
        def put(self, item, *args, **kwargs):
            super().put(item, *args, **kwargs)
            sent.set()
            assert retire.wait(5)

    success = Mock(request_id=1, _done=False, queue=PublishingQueue())
    consumed = Mock(request_id=2, _done=True, queue=queue.Queue())
    pending = Mock(request_id=3, _done=False, queue=queue.Queue())
    driver._results = {1: success, 2: consumed, 3: pending}
    completed = driver.wait_first_completed([consumed, success, pending, consumed, success])
    assert next(completed) is consumed

    reply = SimpleNamespace(client_id=1, result=SimpleNamespace(is_final=True))
    monkeypatch.setattr(rpc_proxy_mixin, "is_llm_response", lambda response: True)
    publish = threading.Thread(target=driver.handle_responses, args=([reply],))
    publish.start()
    assert sent.wait(5)
    assert driver._publish_lock.locked()
    assert not driver._memory_control_lock.locked()
    cause = RuntimeError("injected stall")
    failure = threading.Thread(target=driver._fail_worker_group, args=(cause,))
    failure.start()
    retire.set()
    publish.join(timeout=5)
    failure.join(timeout=5)
    assert not publish.is_alive() and not failure.is_alive()
    assert next(completed) is success
    with pytest.raises(EngineDeadError, match="injected stall") as raised:
        next(completed)
    assert success.queue.get_nowait() is reply and success.queue.empty()
    assert driver._results == {2: consumed, 3: pending}
    assert raised.value.root_cause is cause
    assert pending.queue.get_nowait() is not raised.value
    driver._fail_memory_group()
    assert driver._memory_control_failed and driver._fatal_error is cause
    assert pending.queue.empty()


@pytest.mark.gpu2
@pytest.mark.parametrize("asynchronous", [False, True])
def test_off_never_arms_a_live_monitor(asynchronous, monkeypatch):
    driver = _driver([])
    gate = driver._gate = Mock()
    driver._start_vote_failure_monitor = Mock(side_effect=AssertionError)
    driver._vote_port = 0
    driver.call_all_ray_workers = Mock(return_value=[])
    monkeypatch.setattr(ray, "wait", lambda refs, **kw: (refs[:1], refs[1:]))
    monkeypatch.setattr(ray, "get", lambda ref: False)
    monkeypatch.setattr(ray, "kill", Mock())
    if asynchronous:
        asyncio.run(driver.setup_engine_remote_async())
    else:
        driver.setup_engine_remote()
    gate.acknowledge.remote.assert_called_once()
    driver._start_vote_failure_monitor.assert_not_called()
    assert driver._vote_monitor_stop is None
    driver._fail_memory_group()
    assert driver._memory_control_failed


@pytest.mark.gpu2
def test_only_vote_setup_has_a_deadline(monkeypatch):
    from tensorrt_llm.llmapi.engine_client import ray_executor

    driver = _driver([])
    gate = driver._gate = Mock()
    begin = gate.wait_for_begin.remote.return_value
    verdict = gate.verdict.remote.return_value
    clock = Mock(return_value=0)
    monkeypatch.setattr(ray_executor, "time", SimpleNamespace(monotonic=clock))
    monkeypatch.setattr(ray, "get", lambda ref: False)

    # Empty polls simulate an hour of loading and another hour of warmup.
    worker = object()
    events = iter([None, begin, verdict, gate.acknowledge.remote.return_value, None, worker])

    def wait(refs, **kwargs):
        ready = next(events)
        if ready is None:
            clock.return_value += 3600
            return [], refs
        assert ready in refs
        return [ready], [ref for ref in refs if ref != ready]

    monkeypatch.setattr(ray, "wait", wait)
    assert driver._wait_setup([worker], verdict) == [False]

    events = iter([begin, None])
    with pytest.raises(TimeoutError, match="vote transport setup"):
        driver._wait_setup([], verdict)


@pytest.mark.gpu2
def test_deferred_setup_is_single_use_even_after_cancellation():
    driver = _driver([])
    driver._setup_state = "new"
    entered = threading.Event()
    release = threading.Event()

    def start():
        entered.set()
        assert release.wait(5)
        driver._transition("starting", "workers")

    driver._init_workers = start

    async def exercise():
        launch = asyncio.create_task(driver.init_workers_async())
        assert await asyncio.to_thread(entered.wait, 5)
        with pytest.raises(RuntimeError, match="starting"):
            await driver.init_workers_async()
        with (
            pytest.raises(RuntimeError, match="not ready"),
            driver._memory_control(require_running=True),
        ):
            pytest.fail("admitted before startup")
        launch.cancel()
        with pytest.raises(asyncio.CancelledError):
            await launch
        release.set()
        with pytest.raises(RuntimeError, match="failed"):
            await driver.init_workers_async()

    asyncio.run(exercise())
    assert driver._setup_state == "failed"
    driver.setup_mainloop.assert_not_called()
