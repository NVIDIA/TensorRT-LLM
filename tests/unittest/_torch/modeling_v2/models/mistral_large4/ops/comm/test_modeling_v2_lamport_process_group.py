# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU regressions for the Lamport process group's cross-node rendezvous."""

import os
import socket
from unittest.mock import MagicMock, Mock

import pytest
import torch
import torch.distributed as dist
from torch.distributed.constants import default_pg_timeout

import tensorrt_llm._utils as utils
from tensorrt_llm._torch.disaggregation.native import utils as native_utils
from tensorrt_llm._torch.modeling_v2.models.mistral_large4.kernels import _lamport

pytestmark = pytest.mark.cpu_only


@pytest.fixture
def process_group(monkeypatch):
    for name in ("MASTER_ADDR", "MASTER_PORT", "RANK", "WORLD_SIZE"):
        monkeypatch.setenv(name, "")
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)
    initialize = Mock()
    monkeypatch.setattr(dist, "init_process_group", initialize)
    return initialize


def _mpi_comm(monkeypatch, rank, address=None):
    comm = Mock()
    comm.Get_size.return_value = 8
    comm.Get_rank.return_value = rank
    comm.bcast.side_effect = lambda value, root: value if rank == root else address
    monkeypatch.setattr(utils, "mpi_comm", lambda: comm)
    return comm


@pytest.mark.parametrize("dns_addr", ["127.0.1.1", "172.17.0.2"])
def test_mpi_root_broadcasts_routable_address_via_get_local_ip(
    monkeypatch, process_group, dns_addr
):
    comm = _mpi_comm(monkeypatch, rank=0)
    monkeypatch.setattr(socket, "gethostname", lambda: "rank-zero")
    monkeypatch.setattr(socket, "gethostbyname", lambda name: dns_addr)
    route = MagicMock()
    route.__enter__.return_value = route
    route.getsockname.return_value = ("10.20.30.40", 54321)

    def _udp_socket(family=socket.AF_INET, kind=socket.SOCK_STREAM):
        assert (family, kind) == (socket.AF_INET, socket.SOCK_DGRAM)
        return route

    monkeypatch.setattr(socket, "socket", _udp_socket)
    fake_store = Mock(port=23456)
    tcp_store = Mock(return_value=fake_store)
    monkeypatch.setattr(dist, "TCPStore", tcp_store)

    _lamport.ensure_process_group(rank=0, world=8)

    route.connect.assert_called_once_with(("10.255.255.255", 1))
    tcp_store.assert_called_once()
    assert tcp_store.call_args.args == ("10.20.30.40", 0, 8)
    assert tcp_store.call_args.kwargs["is_master"] is True
    assert tcp_store.call_args.kwargs["timeout"] == default_pg_timeout
    assert tcp_store.call_args.kwargs["wait_for_workers"] is False
    comm.bcast.assert_called_once_with(("10.20.30.40", 23456, False, None), root=0)
    assert os.environ["MASTER_ADDR"] == ""
    assert os.environ["MASTER_PORT"] == ""
    process_group.assert_called_once_with(
        backend="nccl",
        rank=0,
        world_size=8,
        device_id=torch.device("cuda", 2),
        store=fake_store,
    )


def test_explicit_rendezvous_environment_skips_discovery(monkeypatch, process_group):
    for name, value in {
        "MASTER_ADDR": "explicit-master.example",
        "MASTER_PORT": "34567",
        "RANK": "3",
        "WORLD_SIZE": "8",
    }.items():
        monkeypatch.setenv(name, value)
    single_comm = Mock()
    single_comm.Get_size.return_value = 1
    single_comm.Get_rank.return_value = 0
    monkeypatch.setattr(utils, "mpi_comm", lambda: single_comm)
    discover = Mock(side_effect=AssertionError("Explicit rendezvous must not discover an address"))
    monkeypatch.setattr(native_utils, "get_local_ip", discover)

    _lamport.ensure_process_group(rank=3, world=8)

    discover.assert_not_called()
    single_comm.bcast.assert_not_called()
    assert os.environ["MASTER_ADDR"] == "explicit-master.example"
    assert os.environ["MASTER_PORT"] == "34567"
    process_group.assert_called_once_with(
        backend="nccl", rank=3, world_size=8, device_id=torch.device("cuda", 2)
    )


def test_mpi_nonroot_uses_broadcast_address(monkeypatch, process_group):
    comm = _mpi_comm(monkeypatch, rank=5, address=("10.20.30.40", 23456, False, None))
    discover = Mock(side_effect=AssertionError("Only rank zero chooses the rendezvous address"))
    monkeypatch.setattr(native_utils, "get_local_ip", discover)
    open_socket = Mock(side_effect=AssertionError("Only rank zero chooses the rendezvous port"))
    monkeypatch.setattr(socket, "socket", open_socket)
    fake_store = Mock()
    tcp_store = Mock(return_value=fake_store)
    monkeypatch.setattr(dist, "TCPStore", tcp_store)

    _lamport.ensure_process_group(rank=5, world=8)

    discover.assert_not_called()
    open_socket.assert_not_called()
    comm.bcast.assert_called_once_with(None, root=0)
    tcp_store.assert_called_once()
    assert tcp_store.call_args.args == ("10.20.30.40", 23456, 8)
    assert tcp_store.call_args.kwargs["is_master"] is False
    assert tcp_store.call_args.kwargs["timeout"] == default_pg_timeout
    assert os.environ["MASTER_ADDR"] == ""
    assert os.environ["MASTER_PORT"] == ""
    process_group.assert_called_once_with(
        backend="nccl",
        rank=5,
        world_size=8,
        device_id=torch.device("cuda", 2),
        store=fake_store,
    )


def test_build_workspace_sizes_ready_flags_by_four_row_blocks(monkeypatch):
    import torch.distributed._symmetric_memory as symm_mem

    allocations = []

    def fake_empty(shape, *, dtype, device):
        allocations.append((tuple(shape), dtype))
        return torch.empty(shape, dtype=dtype, device="cpu")

    class _FakeHandle:
        multicast_ptr = 0

        def __init__(self, tensor):
            self._tensor = tensor

        def get_buffer(self, peer, shape, dtype):
            assert tuple(shape) == tuple(self._tensor.shape)
            assert dtype == self._tensor.dtype
            return self._tensor

    monkeypatch.setattr(_lamport, "ensure_process_group", lambda rank, world: None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(symm_mem, "empty", fake_empty)
    monkeypatch.setattr(symm_mem, "rendezvous", lambda tensor, group: _FakeHandle(tensor))
    monkeypatch.setattr(
        torch, "zeros", lambda size, dtype, device: torch.empty(size, dtype=dtype, device="cpu")
    )
    monkeypatch.setattr(
        torch, "tensor", lambda data, dtype, device: torch.as_tensor(data, dtype=dtype)
    )
    monkeypatch.setattr(dist, "all_reduce", lambda tensor, op, group: None)
    monkeypatch.setattr(_lamport._ar, "compile_pure_for_rank", lambda *a, **kw: "pure")
    monkeypatch.setattr(_lamport._ar, "compile_fused_for_rank", lambda *a, **kw: "fused")
    monkeypatch.setattr(_lamport._ar, "compile_fused_out_quant_for_rank", lambda *a, **kw: "quant")
    monkeypatch.setattr(_lamport._ar, "compile_fused_twoshot_for_rank", lambda *a, **kw: "twoshot")

    ws = _lamport.build_workspace(hidden=8, eps=1e-5, max_rows=32768, rank=0, world=8)
    assert allocations == [
        ((3, 8, 32768 * 8), torch.bfloat16),
        ((3, 2, 8192), torch.int32),
    ]
    assert tuple(ws.flags.shape) == (3, 2, 8192)
    assert ws.flags.numel() * ws.flags.element_size() == 192 * 1024
    assert all(tuple(pf.shape) == (3, 2, 8192) for pf in ws.peer_flags)

    allocations.clear()
    ws_odd = _lamport.build_workspace(hidden=8, eps=1e-5, max_rows=10, rank=0, world=4)
    assert allocations == [
        ((3, 4, 10 * 8), torch.bfloat16),
        ((3, 2, 3), torch.int32),
    ]
    assert tuple(ws_odd.flags.shape) == (3, 2, 3)
