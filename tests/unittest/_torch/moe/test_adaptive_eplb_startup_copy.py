# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, local
from types import SimpleNamespace

import pytest

from tensorrt_llm._torch.moe.fused_moe.adaptive_eplb import balancer as module

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize(
    "failure", [None, "ready", "event", "batch", "record_end", "wait", "time", "fence"]
)
def test_prepare_runtime_copy_vote(monkeypatch, failure):
    worker = local()
    barrier = Barrier(2, timeout=5)
    votes = [[], []]
    batches, fences = [0, 0], [0, 0]

    def check(stage):
        if worker.rank == 1 and stage == failure:
            raise RuntimeError(stage)

    def gather(value):
        mine = votes[worker.rank]
        mine.append(value)
        barrier.wait()
        return [rank[len(mine) - 1] for rank in votes]

    class Event:
        def __init__(self, **kwargs):
            check("event")

        def record(self, stream):
            if batches[worker.rank]:
                check("record_end")

        def synchronize(self):
            check("wait")

        def elapsed_time(self, end):
            check("time")
            return 2 + worker.rank

    def batch(*args):
        batches[worker.rank] += 1
        check("batch")
        if failure == "fence" and worker.rank == 1:
            raise RuntimeError("partial copy")

    def fence():
        fences[worker.rank] += 1
        check("fence")

    transport = module.PeerSlotTransport
    monkeypatch.setattr(module, "PeerSlotTransport", lambda mapping: mapping)
    monkeypatch.setattr(module, "find_backends", lambda *args: {0: object()})
    monkeypatch.setattr(module, "prepare_layers", lambda *args: None)
    monkeypatch.setattr(module, "nvlink_domain_error", lambda comm: (None, 1))
    monkeypatch.setattr(module, "_plan_layer", lambda *args: SimpleNamespace(expert_bytes=8))
    monkeypatch.setattr(
        module, "migrate_model_weights", lambda *args: SimpleNamespace(synchronize=fence)
    )
    monkeypatch.setattr(module.torch.cuda, "Event", Event)
    monkeypatch.setattr(module.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(module.torch.cuda, "synchronize", lambda: check("ready"))

    def run(rank):
        worker.rank = rank
        peer = object.__new__(transport)
        peer.ep_rank = rank
        peer._comm = SimpleNamespace(allgather=gather)
        peer._addresses = {0: [((100, 200), 8)]}
        peer._copy_batch = batch
        state = SimpleNamespace(
            mapping=peer,
            ep_rank=rank,
            ep_size=2,
            num_slots=8,
            config=SimpleNamespace(balance="auto", time_model="auto"),
            layers=[SimpleNamespace(layer_idx=0, expert_count=4)],
            platform_gap=lambda backend: None,
        )
        try:
            module.AdaptiveMoeLoadBalancer.prepare_runtime(state, None)
        except RuntimeError as error:
            return str(error)
        return state._pending[-1]

    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(run, range(2)))
    expected = f"adaptive EPLB startup copy failed on EP rank 1: RuntimeError: {failure}"
    assert results == ([expected, expected] if failure else [3, 3])
    assert [len(v) for v in votes] == [2 if failure == "ready" else 3] * 2
    if failure in ("ready", "event"):
        assert batches[1] == 0
    assert batches[0] == (0 if failure == "ready" else 2)
    assert fences == [0, int(failure in ("batch", "record_end", "wait", "fence"))]
