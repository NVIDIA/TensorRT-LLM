# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ray overlap votes use Gloo unless every affected rank explicitly opts in."""

import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tensorrt_llm._torch.distributed.communicator import Distributed, ReduceOp, TorchDist
from tensorrt_llm.executor.ray import vote_monitor as monitor

pytestmark = pytest.mark.cpu_only


@pytest.mark.parametrize("setting", [None, "0", "true", "1"])
def test_overlap_votes_require_unanimous_opt_in(monkeypatch, setting):
    if setting is None:
        monkeypatch.delenv(monitor.VOTE_ENV, raising=False)
    else:
        monkeypatch.setenv(monitor.VOTE_ENV, setting)
    setup = monitor.VoteSetup(Mock(), 0)
    comm = Mock(world_size=2, sm_free_object_collectives_status="probe declined")
    comm._world_gather.side_effect = lambda value: [value, value]
    comm.use_sm_free_object_collectives.return_value = False
    if setting == "1":
        with pytest.raises(ValueError, match="probe declined"):
            setup.configure(comm, True)
        comm._init_cuda_object_groups.assert_called_once_with(sm_free=True)
        comm.use_sm_free_object_collectives.assert_called_once()
    else:
        setup.configure(comm, True)
        comm._init_cuda_object_groups.assert_not_called()
        comm.use_sm_free_object_collectives.assert_not_called()
    assert setup.comm is None


def test_mixed_ranks_decline_before_creating_groups(monkeypatch):
    monkeypatch.setenv(monitor.VOTE_ENV, "1")
    comm = Mock(world_size=2)
    comm._world_gather.return_value = [(False, True), (True, False)]
    with pytest.raises(ValueError, match="All ranks"):
        monitor.VoteSetup(None, 0).configure(comm, False)
    comm._init_cuda_object_groups.assert_not_called()


def test_singleton_never_probes(monkeypatch):
    monkeypatch.setenv(monitor.VOTE_ENV, "1")
    comm = Mock(world_size=1)
    monitor.VoteSetup(None, 0).configure(comm, True)
    assert not comm.mock_calls


def test_actual_target_and_draft_override_requested_family(monkeypatch):
    from tensorrt_llm._torch.moe.fused_moe.moe_resolution import moe_impl_request
    from tensorrt_llm._torch.pyexecutor.py_executor_creator import _uses_megamoe

    def leaf(tactic, quant):
        cls = moe_impl_request(tactic=tactic).narrowed_to({quant}).impls[0]
        layer = object.__new__(cls)
        torch.nn.Module.__init__(layer)
        return layer

    model = torch.nn.Module()
    model.target = leaf("cutedsl", "mxfp8")
    assert not _uses_megamoe(model)
    monkeypatch.setenv(monitor.VOTE_ENV, "1")
    setup = monitor.VoteSetup(None, 0)
    monkeypatch.setattr(Distributed, "vote_setup", setup)
    comm = Mock(world_size=2)
    comm._world_gather.side_effect = lambda value: [value, value]
    setup.configure(comm, _uses_megamoe(model))
    comm._init_cuda_object_groups.assert_called_once_with()
    comm.use_sm_free_object_collectives.assert_not_called()
    model.draft = leaf("mega_moe", "nvfp4")
    assert _uses_megamoe(model)


@pytest.mark.parametrize("overlap", [False, True])
def test_unregistered_megamoe_workspace_is_scoped_to_overlapping_engine(monkeypatch, overlap):
    monkeypatch.setenv(monitor.VOTE_ENV, "1")
    setup = monitor.VoteSetup(None, 0)
    monkeypatch.setattr(Distributed, "vote_setup", setup)
    # Modeling V2 builds providers directly, without a registry leaf.
    Distributed.record_megamoe_workspace()
    comm = Mock(world_size=2, sm_free_object_collectives_status="probe declined")
    comm._world_gather.side_effect = lambda value: [value, value]
    comm.use_sm_free_object_collectives.return_value = False
    if overlap:
        with pytest.raises(ValueError, match="probe declined"):
            setup.configure(comm, False, overlap=overlap)
        comm._init_cuda_object_groups.assert_called_once_with(sm_free=True)
    else:
        setup.configure(comm, True, overlap=overlap)
        comm._init_cuda_object_groups.assert_called_once_with()
        comm.use_sm_free_object_collectives.assert_not_called()

    # An earlier engine's cached provider alone must not select MegaMoE.
    next_setup = monitor.VoteSetup(None, 0)
    monkeypatch.setattr(Distributed, "vote_setup", next_setup)
    comm.reset_mock()
    next_setup.configure(comm, False)
    comm._init_cuda_object_groups.assert_called_once_with()


def test_watchdog_renews_while_process_group_waits_for_peer(monkeypatch):
    import torch.distributed as dist

    monkeypatch.setenv(monitor.VOTE_ENV, "1")
    store = dist.TCPStore("127.0.0.1", 0, 1, True, timeout=timedelta(seconds=30))
    observer = store.clone()
    setup = monitor.VoteSetup(store, 0)
    comm = Mock(world_size=2)
    comm._world_gather.side_effect = lambda value: [value, value]
    comm.sm_free_vote_failure.return_value = None
    entered = threading.Event()

    def wait_for_peer():
        group = dist.PrefixStore("default_pg", store)
        entered.set()
        return group.get("peer")

    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(wait_for_peer)
        try:
            assert entered.wait(5)
            setup.configure(comm, True)
            key = monitor.heartbeat_key(0)
            observer.wait([key], timedelta(seconds=5))
            assert int(observer.get(key)) > 0
            assert not pending.done()
        finally:
            setup.stop.set()
            dist.PrefixStore("default_pg", observer).set("peer", "ready")
            if setup.thread is not None:
                setup.thread.join(timeout=5)
        assert pending.result(timeout=5) == b"ready"
        assert not setup.thread.is_alive()


def _check_min(rank, rendezvous):
    import torch.distributed as dist

    dist.init_process_group(
        "gloo", init_method=rendezvous, world_size=2, rank=rank, timeout=timedelta(seconds=30)
    )
    try:
        comm = object.__new__(TorchDist)
        comm._cuda_obj_pgs = {}
        comm._votes_ready = True
        comm.mapping = SimpleNamespace(tp_group_pg=dist.group.WORLD)
        for reduce in (comm.allreduce, comm.tp_allreduce):
            for limit in (0.0, 1234567.125001, float("inf")):
                capacity = 2000000 if rank else limit
                assert reduce(float(capacity), ReduceOp.MIN) == min(limit, 2000000)
            assert reduce(sys.maxsize, ReduceOp.MIN) == sys.maxsize
    finally:
        dist.destroy_process_group()


def test_gloo_world_and_tp_capacity(tmp_path):
    torch.multiprocessing.spawn(_check_min, args=((tmp_path / "rendezvous").as_uri(),), nprocs=2)


@pytest.mark.parametrize("permanent", [False, True])
def test_watchdog_latches_failure_and_retries_lost_writes(monkeypatch, permanent):
    clock = Mock(return_value=0)
    monkeypatch.setattr(monitor, "time", SimpleNamespace(monotonic=clock))
    store = Mock()
    store.check.return_value = False
    store.set.side_effect = [RuntimeError("lost renewal"), None]
    store.compare_set.side_effect = [
        RuntimeError("dropped"),
        RuntimeError("dropped") if permanent else b"ok",
    ]
    worker = monitor.VoteSetup(store, 0)
    worker.comm = Mock()
    worker.comm.sm_free_vote_failure.side_effect = [None, None, "first failure"]
    leases = monitor.VoteLeases(store, 1)
    assert not worker.poll() and not worker.poll()
    assert worker.failure is None
    assert not worker.poll()
    assert worker.poll() != permanent
    assert store.compare_set.call_count == 2 and store.set.call_count == 2
    assert "first failure" in store.compare_set.call_args.args[-1]
    if permanent:
        clock.return_value = monitor.LEASE_TIMEOUT_S + 1
        assert "rank 0" in leases.failure()


def test_expire_only_unchanged_unretired_ranks(monkeypatch):
    clock = Mock(return_value=0)
    monkeypatch.setattr(monitor, "time", SimpleNamespace(monotonic=clock))
    store = Mock()
    store.check.side_effect = lambda keys: keys[0] != monitor.FAILURE_KEY
    store.get.return_value = b"7"
    leases = monitor.VoteLeases(store, 2)
    assert leases.failure() is None
    leases.retire(0)
    clock.return_value = monitor.LEASE_TIMEOUT_S + 1
    assert "rank 1" in leases.failure()
    leases.retire(1)
    assert leases.failure() is None
