# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU regressions for Lamport MPI process-group rendezvous across worker reuse and split comms."""

from __future__ import annotations

import os
import socket
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
from torch.distributed.constants import default_pg_timeout

import tensorrt_llm._utils as utils
from tensorrt_llm._torch.disaggregation.native import utils as native_utils
from tensorrt_llm._torch.modeling_v2.models.glm_moe_dsa.glm_5_2_nvfp4__sm_103__tep4.ops.comm import (
    _lamport as glm_lamport,
)
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels import (
    _lamport as mistral_lamport,
)
from tensorrt_llm._torch.moe.fused_moe.mega_moe.mega_moe_deepgemm import MegaMoEDeepGemm

pytestmark = pytest.mark.cpu_only


def _mock_comm(*, rank: int, world: int, bcast=None):
    comm = Mock()
    comm.Get_rank.return_value = rank
    comm.Get_size.return_value = world
    comm.bcast.side_effect = bcast if bcast is not None else (lambda value, root: value)
    comm.allgather.side_effect = lambda name: [name] * world
    return comm


def test_lamport_reused_worker_uses_distinct_tcp_stores_and_fresh_namespaces(monkeypatch):
    """Repeated Lamport inits under stale launcher env get distinct real TCPStore ports."""
    for key, val in {
        "MASTER_ADDR": "127.0.0.2",
        "MASTER_PORT": "62792",
        "RANK": "0",
        "WORLD_SIZE": "1",
    }.items():
        monkeypatch.setenv(key, val)
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(socket, "gethostname", lambda: "loopback-host")
    monkeypatch.setattr(socket, "gethostbyname", lambda _name: "127.0.0.1")

    captured_stores: list[dist.TCPStore] = []

    def _record_init(**kwargs):
        captured_stores.append(kwargs.get("store"))

    monkeypatch.setattr(dist, "init_process_group", _record_init)

    retained_stores: list[dist.TCPStore] = []
    ports: list[int] = []

    for lifecycle in range(2):
        broadcast_payload: list[object] = []

        def _bcast_root(value, root):
            broadcast_payload.append(value)
            return value

        comm_rank0 = _mock_comm(rank=0, world=2, bcast=_bcast_root)
        monkeypatch.setattr(utils, "mpi_comm", lambda c=comm_rank0: c)
        glm_lamport.ensure_process_group(rank=0, world=2)
        root_store = captured_stores[-1]
        assert isinstance(root_store, dist.TCPStore)
        assert root_store.host == "127.0.0.1"
        ports.append(root_store.port)
        retained_stores.append(root_store)
        comm_rank1 = _mock_comm(rank=1, world=2, bcast=lambda _val, root: broadcast_payload[0])
        monkeypatch.setattr(utils, "mpi_comm", lambda c=comm_rank1: c)
        glm_lamport.ensure_process_group(rank=1, world=2)
        peer_store = captured_stores[-1]
        assert isinstance(peer_store, dist.TCPStore)
        # Non-blocking check before writing so reconnecting to lifecycle 0's retained
        # store fails immediately instead of blocking in Store.get().
        assert not peer_store.check(["comm_id"])
        root_store.set("comm_id", f"comm-{lifecycle}")
        assert peer_store.get("comm_id") == f"comm-{lifecycle}".encode()

    assert ports[0] != ports[1]
    assert retained_stores[0].get("comm_id") == b"comm-0"
    assert os.environ["MASTER_ADDR"] == "127.0.0.2"
    assert os.environ["MASTER_PORT"] == "62792"
    assert os.environ["RANK"] == "0"
    assert os.environ["WORLD_SIZE"] == "1"


@pytest.mark.parametrize(
    ("env_rank", "env_world"),
    [("1", "4"), ("5", "8")],
)
def test_lamport_split_model_comm_uses_subcomm_fresh_store(monkeypatch, env_rank, env_world):
    """Split MPI workers rendezvous on their model sub-comm even when launcher env is set."""
    for key, val in {
        "MASTER_ADDR": "fixed-host",
        "MASTER_PORT": "29500",
        "RANK": env_rank,
        "WORLD_SIZE": env_world,
    }.items():
        monkeypatch.setenv(key, val)

    sub_comm = _mock_comm(
        rank=1, world=4, bcast=lambda _val, root: ("10.0.0.10", 41234, False, None)
    )
    monkeypatch.setattr(utils, "mpi_comm", lambda: sub_comm)
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    fake_store = Mock()
    tcp_store = Mock(return_value=fake_store)
    monkeypatch.setattr(dist, "TCPStore", tcp_store)
    init_pg = Mock()
    monkeypatch.setattr(dist, "init_process_group", init_pg)

    glm_lamport.ensure_process_group(rank=1, world=4)

    sub_comm.bcast.assert_called_once_with(None, root=0)
    init_pg.assert_called_once_with(
        backend="nccl",
        rank=1,
        world_size=4,
        device_id=torch.device("cuda", 1),
        store=fake_store,
    )

    # A mismatch against the configured subgroup must fail before any collective,
    # even under python -O where assert statements are removed.
    sub_comm.bcast.reset_mock()
    tcp_store.reset_mock()
    init_pg.reset_mock()
    with pytest.raises(RuntimeError, match="expected rank 5 of 8"):
        glm_lamport.ensure_process_group(rank=5, world=8)
    sub_comm.bcast.assert_not_called()
    tcp_store.assert_not_called()
    init_pg.assert_not_called()


@pytest.mark.parametrize(
    ("caller", "discovered_addr"),
    [
        (lambda: glm_lamport.ensure_process_group(rank=0, world=4), "10.20.30.40"),
        (lambda: mistral_lamport.ensure_process_group(rank=0, world=4), "10.20.30.41"),
        (MegaMoEDeepGemm._maybe_init_dist_from_mpi, "10.20.30.40"),
    ],
    ids=["glm_lamport", "mistral_lamport", "deepgemm"],
)
@pytest.mark.parametrize(
    ("master_addr", "master_port", "use_launcher_addr"),
    [
        ("10.20.30.50", "29500", True),
        ("127.0.0.1", None, False),
    ],
    ids=["complete_launcher", "missing_master_port"],
)
def test_rank_zero_mpi_launcher_addr_selection(
    monkeypatch, caller, discovered_addr, master_addr, master_port, use_launcher_addr
):
    """Rank 0 keeps MASTER_ADDR on a fresh port only when the launcher env is complete."""
    monkeypatch.setenv("MASTER_ADDR", master_addr)
    if master_port is None:
        monkeypatch.delenv("MASTER_PORT", raising=False)
    else:
        monkeypatch.setenv("MASTER_PORT", master_port)
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "4")

    comm = _mock_comm(rank=0, world=4)
    comm.allgather.side_effect = lambda _name: ["node0", "node0", "node1", "node1"]
    monkeypatch.setattr(utils, "mpi_comm", lambda: comm)
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(socket, "gethostname", lambda: "node0")
    monkeypatch.setattr(
        socket, "gethostbyname", lambda _name: "127.0.1.1" if use_launcher_addr else "10.20.30.40"
    )
    monkeypatch.setattr(
        native_utils, "get_local_ip", lambda: "127.0.0.1" if use_launcher_addr else "10.20.30.41"
    )

    fake_store = Mock(port=45123)
    tcp_store = Mock(return_value=fake_store)
    monkeypatch.setattr(dist, "TCPStore", tcp_store)
    init_pg = Mock()
    monkeypatch.setattr(dist, "init_process_group", init_pg)

    caller()

    expected_addr = master_addr if use_launcher_addr else discovered_addr
    tcp_store.assert_called_once_with(
        expected_addr,
        0,
        4,
        is_master=True,
        timeout=default_pg_timeout,
        wait_for_workers=False,
    )
    comm.bcast.assert_called_once()
    init_pg.assert_called_once_with(
        backend="nccl",
        rank=0,
        world_size=4,
        device_id=torch.device("cuda", 0),
        store=fake_store,
    )


def test_lamport_non_mpi_launcher_honors_matching_env(monkeypatch):
    """Genuine non-MPI launches with valid matching env use env:// without touching MPI."""
    single_comm = _mock_comm(rank=0, world=1)
    monkeypatch.setattr(utils, "mpi_comm", lambda: single_comm)
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)
    init_pg = Mock()
    monkeypatch.setattr(dist, "init_process_group", init_pg)

    for key, val in {
        "MASTER_ADDR": "launcher-host",
        "MASTER_PORT": "29501",
        "RANK": "2",
        "WORLD_SIZE": "4",
    }.items():
        monkeypatch.setenv(key, val)

    glm_lamport.ensure_process_group(rank=2, world=4)

    single_comm.bcast.assert_not_called()
    init_pg.assert_called_once_with(
        backend="nccl",
        rank=2,
        world_size=4,
        device_id=torch.device("cuda", 2),
    )
