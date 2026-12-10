# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Inject a live vote failure on two NVLink GPUs and verify Ray terminates both actors."""

import queue
import threading
import time
from types import SimpleNamespace

import pytest
import torch

ray = pytest.importorskip("ray")


@ray.remote(num_gpus=1)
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
        from tensorrt_llm._torch.distributed.communicator import TorchDist
        from tensorrt_llm._torch.distributed.sm_free_votes import (
            SmFreeVoteStaging,
            SmSaturator,
            StreamOps,
            run_self_test,
        )
        from tensorrt_llm._utils import set_torch_comm
        from tensorrt_llm.executor.ray import utils

        if self.rank:
            self.store = torch.distributed.TCPStore(host, port, 2, False)
        torch.distributed.init_process_group(
            "cpu:gloo,cuda:nccl",
            store=self.store,
            rank=self.rank,
            world_size=2,
            device_id=self.device,
        )
        self.stream = torch.cuda.Stream(self.device)
        pg = torch.distributed.group.WORLD
        cpu_pg = torch.distributed.new_group(backend="gloo")
        reason = SmFreeVoteStaging.local_problem(self.device)
        reasons = [None, None]
        torch.distributed.all_gather_object(reasons, reason, group=cpu_pg)
        if any(reasons):
            return next(reason for reason in reasons if reason)
        self.vote = SmFreeVoteStaging(pg, self.device)
        self.vote.connect()

        def gather(value):
            values = [None, None]
            torch.distributed.all_gather_object(values, value, group=cpu_pg)
            return values

        ok, detail = run_self_test(
            [self.vote], StreamOps(self.stream), gather, SmSaturator(self.device)
        )
        assert ok, detail
        comm = object.__new__(TorchDist)
        comm._cuda_obj_sm_free = {pg: self.vote}
        set_torch_comm(comm)
        utils.SM_FREE_VOTE_TIMEOUT_S = 2
        threading.Thread(
            target=utils.watch_sm_free_votes,
            args=(threading.Event(), self.store, self.rank),
            daemon=True,
        ).start()
        return None

    def healthy(self):
        with torch.cuda.stream(self.stream):
            return self.vote.allgather_words(self.rank + 7, torch.int64).tolist()

    def inject(self, fault):
        if self.rank == 0 and fault == "blocked_receiver":
            # The root finishes this one-round broadcast. Only the receiver is stuck.
            self.vote._fabric.put_word = lambda *args: None
        if self.rank == 1:
            if fault == "missing_peer":
                return  # Root returns with its stream waiting for our sequence.

            if fault == "put_error":

                def fail_put(*args):
                    raise RuntimeError("injected sequence put failure")

                self.vote._fabric.put_word = fail_put
        with torch.cuda.stream(self.stream):
            self.vote.broadcast_bytes(b"" if self.rank == 0 else None, 0)

    def ping(self):
        return True


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two NVLink GPUs")
@pytest.mark.gpu2
@pytest.mark.parametrize("fault", ["put_error", "missing_peer", "blocked_receiver"])
def test_live_vote_failure_stops_worker_group(fault, setup_ray_cluster):
    from tensorrt_llm.llmapi.engine_client.ray_executor import RayExecutor
    from tensorrt_llm.executor.utils import EngineDeadError

    worker = VoteWorker.options(runtime_env={"env_vars": {"TLLM_DISABLE_MPI": "1"}})
    workers = [worker.remote(rank) for rank in range(2)]
    driver = object.__new__(RayExecutor)
    driver.master_address = ray.util.get_node_ip_address()
    driver.workers = workers
    driver._memory_control_lock = threading.Lock()
    driver._memory_control_failed = False
    driver._memory_operation_active = None
    driver._fatal_error = None
    pending = queue.Queue()
    driver._results = {0: SimpleNamespace(queue=pending)}
    try:
        port = ray.get(workers[0].start_store.remote(driver.master_address), timeout=90)
        reasons = ray.get(
            [w.prepare.remote(driver.master_address, port) for w in workers], timeout=150
        )
        if any(reasons):
            pytest.skip(str(reasons))
        driver._start_vote_failure_monitor(port)
        assert ray.get([w.healthy.remote() for w in workers], timeout=20) == [[7, 8], [7, 8]]
        time.sleep(3)  # An idle engine must outlive the injected two-second deadline.
        assert driver._fatal_error is None
        calls = [w.inject.remote(fault) for w in workers]
        assert ray.get(calls[0], timeout=10) is None  # root does not wait for the peer
        error = pending.get(timeout=20)
        assert isinstance(error, EngineDeadError)
        if fault == "put_error":
            with pytest.raises(ray.exceptions.RayTaskError, match="injected sequence put failure"):
                ray.get(calls[1], timeout=10)
        elif fault == "blocked_receiver":
            with pytest.raises(ray.exceptions.RayActorError):
                ray.get(calls[1], timeout=10)
        else:
            assert ray.get(calls[1], timeout=10) is None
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
